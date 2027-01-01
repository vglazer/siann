#!/usr/bin/env bash
# siann's x86-64 Windows build, checked on a Mac with Apple silicon: in a Windows 11 on ARM VM (UTM), siann built from
# the checkout as the release builds its Windows wheel, then run under Windows' x86-64 emulation (Prism: AVX2, no
# AVX-512, so OpenBLAS runs its Haswell kernel, as on every x86-64 CPU the Windows wheel supports): OpenBLAS's kernel,
# siann's smoke test, then benchmarks/kernel_coverage.py's CPU backend over the whole grid at small size
# (scripts/windows_vm.ps1 does the Windows half). The counterpart of scripts/qemu_x86.sh. For correctness, never timings.
#
#   scripts/windows_vm.sh [--minutes 10]
#
# The VM, once: Windows 11 on ARM in UTM (named by SIANN_WINDOWS_VM_NAME, default Windows-11, started here through
# UTM's utm:// links if it is off), reachable by `ssh` as SIANN_WINDOWS_VM (default utm-windows, an ~/.ssh/config
# entry; macOS's Local Network privacy setting must allow the app this runs from), with Visual Studio's Build Tools
# (C++ workload), rustup (aarch64-pc-windows-msvc) and an x86-64 Python of benchmarks/platforms.json's version at
# SIANN_WINDOWS_PYTHON (default C:\py64\python.exe). Each run installs the rest: Rust as rust-toolchain.toml pins it
# with the x86-64 target, maturin and NumPy at uv.lock's versions. OpenBLAS is the release's own build, from the
# workflow openblas_windows.yml (GitHub's x86-64 runners: its build under emulation in the VM is far too slow),
# fetched once per version and build script and kept in the VM; if no such build exists, start one with
# `gh workflow run openblas_windows.yml --ref main` (about 18 minutes) and run this again.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
VM=${SIANN_WINDOWS_VM:-utm-windows}
VM_NAME=${SIANN_WINDOWS_VM_NAME:-Windows-11}
PYTHON=${SIANN_WINDOWS_PYTHON:-'C:\py64\python.exe'}
BASE='C:\siann-vm'
MINUTES=10
while [[ $# -gt 0 ]]; do
  case "$1" in
    --minutes) MINUTES="$2"; shift 2 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
say() { printf '%s %s\n' "$(date -u +%H:%M:%S)" "$*"; }
vm() { ssh -o BatchMode=yes -o ConnectTimeout=10 "$VM" "$@"; }

# the versions, from the files the release reads
rust=$(awk -F'"' '/^channel = "/ {print $2; exit}' "$ROOT/rust-toolchain.toml")
maturin=$(awk '/^name = "maturin"$/ {getline; gsub(/version = |"/, ""); print; exit}' "$ROOT/uv.lock")
numpy=$(awk '/^name = "numpy"$/ {getline; gsub(/version = |"/, ""); print; exit}' "$ROOT/uv.lock")
openblas=$(awk -F'"' '/OPENBLAS_VERSION: "/ {print $2; exit}' "$ROOT/.github/workflows/release.yml")
key="openblas-windows-$openblas-$(shasum -a 256 "$ROOT/scripts/build_openblas.ps1" | cut -c1-12)"

# the VM, started if it does not answer
if ! vm 'exit 0' 2>/dev/null; then
  say "starting the VM $VM_NAME"
  open "utm://start?name=$VM_NAME"
  for _ in $(seq 36); do sleep 5; vm 'exit 0' 2>/dev/null && break; done
  vm 'exit 0' 2>/dev/null || { say "the VM does not answer on ssh $VM"; exit 2; }
fi

# OpenBLAS: the release's build, fetched once
if ! vm "if exist $BASE\\openblas\\$key\\openblas.lib (exit 0) else (exit 1)"; then
  run=$(gh api "repos/{owner}/{repo}/actions/artifacts?name=$key" \
          --jq '[.artifacts[] | select(.expired | not)] | sort_by(.created_at) | last | .workflow_run.id // empty')
  if [[ -z "$run" ]]; then
    say "no build $key yet: gh workflow run openblas_windows.yml --ref main (about 18 minutes), then run this again"
    exit 3
  fi
  tmp=$(mktemp -d)
  trap 'rm -rf "$tmp"' EXIT
  say "fetching $key (workflow run $run) into the VM"
  gh run download "$run" -n "$key" -D "$tmp"
  vm "mkdir $BASE\\openblas\\$key 2>nul & exit 0"
  scp -q "$tmp/openblas.lib" "$VM:C:/siann-vm/openblas/$key/openblas.lib"
fi

# the checkout: tracked files and new ones git does not ignore, as they stand
say "copying the checkout"
tarball=$(mktemp -t siann-src).tar
(cd "$ROOT" && git ls-files -z --cached --others --exclude-standard | xargs -0 tar -cf "$tarball")
vm "(if exist $BASE\\src rmdir /s /q $BASE\\src) & mkdir $BASE\\src"
scp -q "$tarball" "$VM:C:/siann-vm/src.tar"
rm -f "$tarball"
vm "tar -xf $BASE\\src.tar -C $BASE\\src && del $BASE\\src.tar"

# the run: the Mac kept awake, stopped at the limit
if pmset -g batt | grep -q "AC Power"; then AWAKE=-s; else AWAKE=-i; fi
LIMIT=$(( MINUTES * 3 * 60 ))
say "in the VM (Rust $rust, maturin $maturin, NumPy $numpy, $key): expected about $MINUTES min, stopped after $(( LIMIT / 60 )) min"
set +e
# perl's alarm ends the session at the limit (SIGALRM, exit code 142); caffeinate keeps the Mac awake while it runs
perl -e 'alarm shift; exec @ARGV' "$LIMIT" ssh -o BatchMode=yes "$VM" \
  "powershell -NoProfile -ExecutionPolicy Bypass -File $BASE\\src\\scripts\\windows_vm.ps1 -Src $BASE\\src -OpenBLAS $BASE\\openblas\\$key -Rust $rust -Maturin $maturin -Numpy $numpy -Python $PYTHON" &
pid=$!
caffeinate "$AWAKE" -w "$pid" &
wait "$pid"
code=$?
set -e
if [[ $code -eq 142 ]]; then say "stopped at the limit ($(( LIMIT / 60 )) min)"; fi
say "exit code $code"
exit "$code"
