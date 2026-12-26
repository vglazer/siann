#!/usr/bin/env bash
# siann's NVIDIA tests on a Mac, through Triton's interpreter in a Linux container (Triton publishes Linux wheels
# alone): the tests spread over the container's cores (pytest-xdist), each line stamped with the time of day as it
# comes, a timeout from the stated estimate applied inside the container (stopping the command here would leave
# them running there), the Mac kept awake meanwhile.
#
#   scripts/container_tests.sh --minutes 5 [-n 4] [pytest arguments...]
#   scripts/container_tests.sh --minutes 3 -k wide_search
#
# Before running it checks that the container sees this checkout as it is (a Docker Desktop bind mount can serve
# stale files: it restarts the container if so), rebuilds siann's wheel in the container where the Rust code has
# changed since it was last built there, and copies the Python sources over the installed package. The tests default
# to python/tests/test_torch_nvidia.py; name others among the pytest arguments.
#
# Setup, once: a container (SIANN_CONTAINER, default siann-linux) with this checkout mounted at /src. Its virtual
# environment (SIANN_VENV, default /tmp/siann-env) holds the versions every run of siann's uses
# (benchmarks/platforms.json: Python, PyTorch's CPU build, Triton), with pytest, pytest-xdist and maturin's build of
# siann: this script builds it, and builds it again whenever its versions differ from that file's.
set -euo pipefail

CONTAINER=${SIANN_CONTAINER:-siann-linux}
VENV=${SIANN_VENV:-/tmp/siann-env}
TARGET=/tmp/target-container-tests
WORKERS=4
MINUTES=""
ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --minutes) MINUTES="$2"; shift 2 ;;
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

# the environment, at the versions every run of siann's uses (benchmarks/platforms.json), built again where they differ
want=$(python3 -c "import json; p = json.load(open('$ROOT/benchmarks/platforms.json')); print(p['python'], p['torch'], p['triton'], p['jax'])")
have=$(docker exec "$CONTAINER" bash -c "$VENV/bin/python -c 'import sys, torch, triton, jax; print(\"%d.%d\" % sys.version_info[:2], torch.__version__.split(\"+\")[0], triton.__version__, jax.__version__)' 2>/dev/null || true")
if [[ "$have" != "$want" ]]; then
  read -r py torch triton jax <<< "$want"
  say "the container's environment ($VENV: ${have:-none}) differs from benchmarks/platforms.json ($want): building it (a few minutes)"
  docker exec "$CONTAINER" bash -lc "set -e
    python3 -m pip install -q uv
    python3 -m uv python install $py
    rm -rf $VENV && python3 -m uv venv -q --python $py $VENV
    python3 -m uv pip install -q -p $VENV --index-url https://download.pytorch.org/whl/cpu torch==$torch
    python3 -m uv pip install -q -p $VENV triton==$triton jax==$jax numpy scipy pytest pytest-xdist maturin" 2>&1 | grep -v "notice\]" | stamp
fi

# siann's wheel, built from this checkout's Rust code (rebuilt where it changed since the last build there)
built=$(docker exec "$CONTAINER" bash -c "cat $VENV/.siann_rust_digest 2>/dev/null || true")
digest=$(cd "$ROOT" && find crates -type f \( -name '*.rs' -o -name 'Cargo.toml' -o -name 'Cargo.lock' \) -print0 \
           | sort -z | xargs -0 cat | md5 -q)
if [[ "$built" != "$digest" ]]; then
  say "siann's Rust code changed since the container's wheel was built: building it there (a few minutes)"
  docker exec "$CONTAINER" bash -lc "set -e; cd /src; rm -rf /tmp/container-wheels     # a login shell: cargo's PATH
    CARGO_TARGET_DIR=$TARGET $VENV/bin/maturin build --release -q -i $VENV/bin/python -o /tmp/container-wheels
    python3 -m uv pip install -q -p $VENV --reinstall --no-deps /tmp/container-wheels/siann-*.whl
    echo $digest > $VENV/.siann_rust_digest" 2>&1 | grep -v "notice\]" | stamp
fi

# the Python sources, as they are here, over the installed package
docker exec "$CONTAINER" bash -c "cp /src/python/siann/*.py \$($VENV/bin/python -c 'import siann, os; print(os.path.dirname(siann.__file__))')/"

# the run: the Mac kept awake (on mains power -s, else -i, which also holds on battery), the timeout inside
if pmset -g batt | grep -q "AC Power"; then AWAKE=-s; else AWAKE=-i; fi
LIMIT=$(( MINUTES * 3 * 60 ))
if [[ ${#ARGS[@]} -eq 0 || ! " ${ARGS[*]} " =~ \.py ]]; then ARGS=(python/tests/test_torch_nvidia.py "${ARGS[@]}"); fi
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
