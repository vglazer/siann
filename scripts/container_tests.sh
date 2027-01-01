#!/usr/bin/env bash
# siann's NVIDIA tests on a Mac, through Triton's interpreter in a Linux container (Triton publishes Linux wheels
# alone): the tests spread over the container's cores (pytest-xdist), each line stamped with the time of day as it
# comes, a timeout from the stated estimate applied inside the container (stopping the command here would leave
# them running there), the Mac kept awake meanwhile.
#
#   scripts/container_tests.sh --minutes 5 [-n 4] [pytest arguments...]
#   scripts/container_tests.sh --minutes 3 -k wide_search
#   scripts/container_tests.sh --minutes 6 --coverage cpu      # benchmarks/kernel_coverage.py instead of pytest
#
# With --coverage BACKEND it runs benchmarks/kernel_coverage.py's whole grid for that backend instead (cpu: siann's
# CPU against its NumPy reference, Linux on ARM's OpenBLAS build; nvidia: the Triton kernels through the interpreter,
# at SIANN_COVERAGE_SCALE=small unless set), from a folder inside the container, not the checkout; then merges it.
#
# Before running it checks that the container sees this checkout as it is (a Docker Desktop bind mount can serve
# stale files: it restarts the container if so), builds OpenBLAS there once and siann's wheel with it, as the release
# builds its Linux ARM wheel (again where the Rust code has changed since it was last built there), and copies the Python sources over the installed package. The tests default
# to python/tests/test_torch_nvidia.py; name others among the pytest arguments.
#
# Setup, once: a container (SIANN_CONTAINER, default siann-linux) with this checkout mounted at /src. Its virtual
# environment (SIANN_VENV, default /tmp/siann-env) holds exactly uv.lock's versions (PyTorch's CPU build, Triton,
# JAX, NumPy, pytest, pytest-xdist, maturin...) at the Python of benchmarks/platforms.json, and maturin's build of
# siann: this script builds it, and builds it again whenever the lock or that Python changes.
set -euo pipefail

CONTAINER=${SIANN_CONTAINER:-siann-linux}
VENV=${SIANN_VENV:-/tmp/siann-env}
TARGET=/tmp/target-container-tests
WORKERS=4
MINUTES=""
COVERAGE=""
ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --minutes) MINUTES="$2"; shift 2 ;;
    --coverage) COVERAGE="$2"; shift 2 ;;
    -n) WORKERS="$2"; shift 2 ;;
    *) ARGS+=("$1"); shift ;;
  esac
done
if [[ -z "$MINUTES" ]]; then
  echo "--minutes is required: the run's expected duration, estimated from earlier runs (its timeout is 3 times it)" >&2
  exit 2
fi
ROOT=$(cd "$(dirname "$0")/.." && pwd)
stamp() { while IFS= read -r line; do printf '%s %s\n' "$(date -u +%H:%M:%S)" "$line"; done; }
say() { printf '%s %s\n' "$(date -u +%H:%M:%S)" "$*"; }

# the container, running
if [[ "$(docker inspect -f '{{.State.Running}}' "$CONTAINER" 2>/dev/null)" != "true" ]]; then
  say "starting container $CONTAINER"
  docker start "$CONTAINER" >/dev/null
fi

# its view of this checkout, current (compared by checksum: the bind mount can lag)
fresh() {
  local here there
  here=$(cd "$ROOT" && cat python/siann/*.py python/tests/*.py | md5 -q)
  there=$(docker exec "$CONTAINER" bash -c 'cd /src && cat python/siann/*.py python/tests/*.py | md5sum | cut -d" " -f1')
  [[ "$here" == "$there" ]]
}
if ! fresh; then
  say "the container's view of the checkout is stale: restarting $CONTAINER"
  docker restart "$CONTAINER" >/dev/null
  if ! fresh; then
    say "still stale after a restart: check the mount of $ROOT at /src" >&2
    exit 1
  fi
fi

# the environment: exactly uv.lock's versions (the dev and bench groups, siann's own dependencies), at the Python of
# benchmarks/platforms.json, PyTorch's CPU build at the lock's version; built again whenever the lock or the Python
# changes (a digest of the exported requirements, kept in the environment)
py=$(python3 -c "import json; print(json.load(open('$ROOT/benchmarks/platforms.json'))['python'])")
REQS=$(mktemp)
(cd "$ROOT" && env -u VIRTUAL_ENV uv export --frozen --no-hashes --no-emit-project --group dev --group bench -q -o "$REQS")
want="$py $(md5 -q "$REQS")"
have=$(docker exec "$CONTAINER" bash -c "cat $VENV/.lock_digest 2>/dev/null || true")
if [[ "$have" != "$want" ]]; then
  say "the container's environment ($VENV) differs from uv.lock and Python $py: building it (a few minutes)"
  docker cp "$REQS" "$CONTAINER:/tmp/siann-requirements.txt"
  docker exec "$CONTAINER" bash -lc "set -e
    python3 -m pip install -q --root-user-action=ignore uv
    python3 -m uv python install $py
    rm -rf $VENV && python3 -m uv venv -q --python $py $VENV
    python3 -m uv pip install -q -p $VENV --index-strategy unsafe-best-match \\
      --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple \\
      -r /tmp/siann-requirements.txt
    echo '$want' > $VENV/.lock_digest
    rm -f $VENV/.siann_rust_digest" 2>&1 | grep -v "notice\\]" | stamp
fi
rm -f "$REQS"

# OpenBLAS, as the release's Linux ARM wheel links it (scripts/build_openblas.sh: static, single-threaded, kernels for
# these processors chosen at run time), built once and kept: without it siann's build calls no BLAS, and the BLAS
# paths the tests and the coverage check would run siann's own kernels instead
OPENBLAS=/tmp/openblas-arm
openblas=$(awk -F'"' '/OPENBLAS_VERSION: "/ {print $2; exit}' "$ROOT/.github/workflows/release.yml")
if ! docker exec "$CONTAINER" test -f "$OPENBLAS/libopenblas.a"; then
  say "building OpenBLAS $openblas for ARM (ARMV8, kernels for ARMV8 NEOVERSEN1 NEOVERSEV1 NEOVERSEN2): several minutes, once"
  docker exec "$CONTAINER" bash /src/scripts/build_openblas.sh "$OPENBLAS" "$openblas" ARMV8 \
    "ARMV8 NEOVERSEN1 NEOVERSEV1 NEOVERSEN2" 2>&1 | stamp
fi

# siann's wheel, built from this checkout's Rust code as the release builds it (with OpenBLAS), rebuilt where the code
# or that configuration changed since the last build there
built=$(docker exec "$CONTAINER" bash -c "cat $VENV/.siann_rust_digest 2>/dev/null || true")
digest=$( (cd "$ROOT" && find crates -type f \( -name '*.rs' -o -name 'Cargo.toml' -o -name 'Cargo.lock' \) -print0 \
           | sort -z | xargs -0 cat; echo "openblas $openblas") | md5 -q)
if [[ "$built" != "$digest" ]]; then
  say "siann's Rust code (or its build's configuration) changed since the container's wheel was built: building it there (a few minutes)"
  docker exec "$CONTAINER" bash -lc "set -e; cd /src; rm -rf /tmp/container-wheels     # a login shell: cargo's PATH
    SIANN_OPENBLAS_DIR=$OPENBLAS CARGO_TARGET_DIR=$TARGET $VENV/bin/maturin build --release -q --features openblas \
      -i $VENV/bin/python -o /tmp/container-wheels
    python3 -m uv pip install -q -p $VENV --reinstall --no-deps /tmp/container-wheels/siann-*.whl
    echo $digest > $VENV/.siann_rust_digest" 2>&1 | grep -v "notice\]" | stamp
fi

# the Python sources, as they are here, over the installed package
docker exec "$CONTAINER" bash -c "cp /src/python/siann/*.py \$($VENV/bin/python -c 'import siann, os; print(os.path.dirname(siann.__file__))')/"

# the run: the Mac kept awake (on mains power -s, else -i, which also holds on battery), the timeout inside
if pmset -g batt | grep -q "AC Power"; then AWAKE=-s; else AWAKE=-i; fi
LIMIT=$(( MINUTES * 3 * 60 ))
if [[ -n "$COVERAGE" ]]; then
  SCALE=${SIANN_COVERAGE_SCALE:-$([[ "$COVERAGE" == nvidia ]] && echo small || echo full)}
  WORK=/tmp/coverage-$COVERAGE
  say "kernel_coverage.py --backend $COVERAGE, scale $SCALE, expected about $MINUTES min, stopped after $(( LIMIT / 60 )) min"
  set +e
  caffeinate "$AWAKE" docker exec "$CONTAINER" bash -c "mkdir -p $WORK && cd $WORK && \
    SIANN_TORCH_DEVICE=cpu TRITON_INTERPRET=1 SIANN_COVERAGE_SCALE=$SCALE SIANN_COVERAGE_ONLY=${SIANN_COVERAGE_ONLY:-} \
    PYTHONUNBUFFERED=1 timeout $LIMIT $VENV/bin/python /src/benchmarks/kernel_coverage.py run --backend $COVERAGE && \
    $VENV/bin/python /src/benchmarks/kernel_coverage.py merge --backend $COVERAGE" 2>&1 | stamp
  code=${PIPESTATUS[0]}
  set -e
  if [[ $code -eq 124 ]]; then say "stopped at the timeout ($(( LIMIT / 60 )) min)"; fi
  say "exit code $code"
  exit "$code"
fi
if [[ ${#ARGS[@]} -eq 0 || ! " ${ARGS[*]} " =~ \.py ]]; then ARGS=(python/tests/test_torch_nvidia.py ${ARGS[@]+"${ARGS[@]}"}); fi   # empty ARGS: bash 3.2 under set -u
QUOTED=$(printf '%q ' "${ARGS[@]}")
say "running on $WORKERS workers, expected about $MINUTES min, stopped after $(( LIMIT / 60 )) min: $QUOTED"
set +e
caffeinate "$AWAKE" docker exec "$CONTAINER" bash -c "cd /src && SIANN_TORCH_DEVICE=cpu TRITON_INTERPRET=1 \
  PYTHONUNBUFFERED=1 timeout $LIMIT $VENV/bin/python -m pytest -v -p no:cacheprovider -n $WORKERS $QUOTED" 2>&1 | stamp
code=${PIPESTATUS[0]}
set -e
if [[ $code -eq 124 ]]; then say "stopped at the timeout ($(( LIMIT / 60 )) min): make the slow tests cheaper"; fi
say "exit code $code"
exit "$code"
