#!/usr/bin/env bash
# siann's x86-64 Linux build, checked on a Mac with Apple silicon: built as the release builds its Linux x86-64 wheel
# (static OpenBLAS, x86-64-v3: AVX2 and FMA, siann._build requiring them), then run under QEMU's user-mode emulator,
# which emulates AVX2 (Docker's own x86-64 emulation, Rosetta, stops at SSE4.2, so the wheel refuses to load there):
# siann's smoke test, then benchmarks/kernel_coverage.py's CPU backend, every CPU path against siann's NumPy reference,
# over the whole grid at small size (emulation is many times slower than native). For correctness, never timings.
#
#   scripts/qemu_x86.sh [--minutes 10]
#
# Two containers, made on first use and kept: siann-x86-build (linux/amd64, under Rosetta: it compiles x86-64 code but
# cannot run AVX2) builds the wheel, its OpenBLAS once, siann again whenever the checkout's Rust or Python changed;
# siann-x86-qemu (linux/arm64, Debian's qemu-user) holds the builder's filesystem as an x86-64 root (/rootfs) and runs
# its Python under qemu-x86_64 -cpu max. The versions: Python and Rust from benchmarks/platforms.json, NumPy from
# uv.lock, OpenBLAS from the release workflow. Docker Desktop's Linux VM runs on the Mac's ARM cores, natively; QEMU
# emulates one x86-64 process on its ARM kernel, not a whole x86-64 machine.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
BUILD=${SIANN_X86_BUILD:-siann-x86-build}
QEMU=${SIANN_X86_QEMU:-siann-x86-qemu}
MINUTES=10
while [[ $# -gt 0 ]]; do
  case "$1" in
    --minutes) MINUTES="$2"; shift 2 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
stamp() { while IFS= read -r line; do printf '%s %s\n' "$(date -u +%H:%M:%S)" "$line"; done; }
say() { printf '%s %s\n' "$(date -u +%H:%M:%S)" "$*"; }
py=$(python3 -c "import json; print(json.load(open('$ROOT/benchmarks/platforms.json'))['python'])")
rust=$(python3 -c "import json; print(json.load(open('$ROOT/benchmarks/platforms.json'))['rust'])")
numpy=$(awk '/^name = "numpy"$/ {getline; gsub(/version = |"/, ""); print; exit}' "$ROOT/uv.lock")
maturin=$(awk '/^name = "maturin"$/ {getline; gsub(/version = |"/, ""); print; exit}' "$ROOT/uv.lock")
openblas=$(awk -F'"' '/OPENBLAS_VERSION: "/ {print $2; exit}' "$ROOT/.github/workflows/release.yml")

running() { [[ "$(docker inspect -f '{{.State.Running}}' "$1" 2>/dev/null)" == "true" ]]; }
exists() { docker inspect "$1" >/dev/null 2>&1; }

# the builder: linux/amd64 under Rosetta, with the toolchain and siann's OpenBLAS
if ! exists "$BUILD"; then
  say "making $BUILD (linux/amd64, Python $py, Rust $rust): a few minutes, once"
  docker run -d --platform linux/amd64 --name "$BUILD" -v "$ROOT:/src:ro" "python:$py-slim" sleep infinity >/dev/null
  docker exec "$BUILD" bash -c "set -e
    apt-get update -qq && apt-get install -y -qq build-essential curl >/dev/null
    curl -sSf https://sh.rustup.rs | sh -s -- -y -q --profile minimal --default-toolchain $rust
    pip install -q --root-user-action=ignore maturin==$maturin numpy==$numpy" 2>&1 | grep -v "notice\]" | stamp
fi
running "$BUILD" || docker start "$BUILD" >/dev/null
if ! docker exec "$BUILD" test -f /opt/openblas/libopenblas.a; then
  say "building OpenBLAS $openblas for x86-64 (HASWELL, kernels for HASWELL SKYLAKEX ZEN): several minutes, once"
  docker exec "$BUILD" bash /src/scripts/build_openblas.sh /opt/openblas "$openblas" HASWELL "HASWELL SKYLAKEX ZEN" \
    2>&1 | stamp
fi

# siann, built as the release builds the x86-64 wheel, whenever the checkout's Rust or Python changed; the target named
# so that RUSTFLAGS reach siann's code alone, not the build scripts Cargo runs here (under Rosetta, without AVX2)
digest=$(cd "$ROOT" && find crates python/siann pyproject.toml -type f \( -name '*.rs' -o -name '*.py' -o -name '*.toml' \
           -o -name 'Cargo.lock' \) -print0 | sort -z | xargs -0 cat | md5 -q)
if [[ "$(docker exec "$BUILD" cat /opt/siann-digest 2>/dev/null || true)" != "$digest" ]]; then
  say "building siann for x86-64-v3 from the checkout (a few minutes under Rosetta)"
  docker exec "$BUILD" bash -c "set -e; source \$HOME/.cargo/env
    rm -rf /tmp/build /tmp/wheels && cp -r /src /tmp/build && cd /tmp/build
    rm -rf target .venv
    sed -i 's/^X86_FEATURES: tuple\[str, \.\.\.\] = ()\$/X86_FEATURES: tuple[str, ...] = (\"AVX2\", \"FMA3\")/' python/siann/_build.py
    grep -q '^X86_FEATURES: tuple\[str, ...\] = (\"AVX2\", \"FMA3\")\$' python/siann/_build.py
    RUSTFLAGS='-C target-cpu=x86-64-v3' SIANN_OPENBLAS_DIR=/opt/openblas \
      maturin build --release -q --features openblas --target x86_64-unknown-linux-gnu -i python$py -o /tmp/wheels
    pip install -q --root-user-action=ignore --force-reinstall --no-deps /tmp/wheels/siann-*.whl
    echo $digest > /opt/siann-digest" 2>&1 | grep -v "notice\]" | stamp
fi

# the runner: linux/arm64 with QEMU, the builder's filesystem as its x86-64 root
if ! exists "$QEMU"; then
  say "making $QEMU (linux/arm64, Debian's qemu-user)"
  docker run -d --platform linux/arm64 --name "$QEMU" -v "$ROOT:/src:ro" debian:trixie-slim sleep infinity >/dev/null
  docker exec "$QEMU" bash -c "export DEBIAN_FRONTEND=noninteractive
    apt-get update -qq && apt-get install -y -qq qemu-user >/dev/null" 2>&1 | stamp
fi
running "$QEMU" || docker start "$QEMU" >/dev/null
SITE=/usr/local/lib/python$py/site-packages
if ! docker exec "$QEMU" test -f /rootfs/opt/siann-digest; then
  # the whole filesystem once (minutes: docker export streams all of it, toolchain included, before tar drops that)
  say "copying the builder's filesystem to $QEMU:/rootfs, once (several minutes)"
  docker exec "$QEMU" bash -c "rm -rf /rootfs && mkdir /rootfs"
  docker export "$BUILD" | docker exec -i "$QEMU" tar -x -C /rootfs --exclude=root/.rustup --exclude=root/.cargo \
    --exclude=tmp/build --exclude=proc --exclude=sys --exclude=dev
elif [[ "$(docker exec "$QEMU" cat /rootfs/opt/siann-digest)" != "$digest" ]]; then
  # after that only what a rebuild changes: siann's installed package and the digest
  say "copying the new build of siann to $QEMU:/rootfs"
  docker exec "$QEMU" bash -c "rm -rf /rootfs$SITE/siann /rootfs$SITE/siann-*.dist-info"
  docker exec "$BUILD" bash -c "cd $SITE && tar -c siann siann-*.dist-info" \
    | docker exec -i "$QEMU" tar -x -C "/rootfs$SITE"
  docker exec "$BUILD" cat /opt/siann-digest | docker exec -i "$QEMU" bash -c "cat > /rootfs/opt/siann-digest"
fi

# the run: the Mac kept awake, a timeout inside the container
if pmset -g batt | grep -q "AC Power"; then AWAKE=-s; else AWAKE=-i; fi
LIMIT=$(( MINUTES * 3 * 60 ))
X86="qemu-x86_64 -cpu max -L /rootfs /rootfs/usr/local/bin/python3"
say "under QEMU (x86-64 with AVX2), expected about $MINUTES min, stopped after $(( LIMIT / 60 )) min"
set +e
caffeinate "$AWAKE" docker exec "$QEMU" bash -c "set -e; rm -rf /tmp/cov && mkdir /tmp/cov && cd /tmp/cov
  export PYTHONUNBUFFERED=1 SIANN_COVERAGE_SCALE=small SIANN_COVERAGE_PYTHON='$X86'
  timeout $LIMIT $X86 -I -c 'import siann, numpy; print(\"siann\", siann.__version__, \"numpy\", numpy.__version__)'
  SIANN_EXPECT_BLAS=1 timeout $LIMIT $X86 -I /src/scripts/smoke_test.py
  timeout $LIMIT $X86 /src/benchmarks/kernel_coverage.py run --backend cpu
  $X86 /src/benchmarks/kernel_coverage.py merge --backend cpu" 2>&1 | stamp
code=${PIPESTATUS[0]}
set -e
if [[ $code -eq 124 ]]; then say "stopped at the timeout ($(( LIMIT / 60 )) min)"; fi
say "exit code $code"
exit "$code"
