#!/bin/bash
# Builds OpenBLAS as a static library, single-threaded (USE_THREAD=0; USE_LOCKING=1 keeps it safe to call from
# several threads at once), without Fortran or LAPACK, with kernels for the processors in DYNAMIC_LIST chosen at
# run time, into $1 (libopenblas.a), unless it is there already (restored from a cache).
#
#     scripts/build_openblas.sh DIR VERSION TARGET "LIST"
set -euo pipefail
dir=$1 version=$2 target=$3 list=$4
if [ -f "$dir/libopenblas.a" ]; then
  echo "OpenBLAS $version already built in $dir"
  exit 0
fi
t=$(date +%s)
src=$(mktemp -d)
curl -sL "https://github.com/OpenMathLib/OpenBLAS/releases/download/v${version}/OpenBLAS-${version}.tar.gz" | tar -xz -C "$src"
make -C "$src/OpenBLAS-${version}" -j"$(nproc)" USE_THREAD=0 USE_LOCKING=1 NOFORTRAN=1 NO_LAPACK=1 NO_LAPACKE=1 \
  NO_SHARED=1 DYNAMIC_ARCH=1 DYNAMIC_LIST="$list" TARGET="$target" libs > "$src/build.log" 2>&1 \
  || { tail -40 "$src/build.log"; exit 1; }
mkdir -p "$dir"
cp "$src/OpenBLAS-${version}/libopenblas.a" "$dir/"
echo "OpenBLAS $version built in $(( $(date +%s) - t )) s: $(du -h "$dir/libopenblas.a" | cut -f1)"
