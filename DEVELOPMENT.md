# Development

*Part of the [siann documentation](README.md#documentation).*

[Code layout](#code-layout), at the end, describes how the code is organized; [IMPLEMENTATION](IMPLEMENTATION.md)
how it works.

## Setup

You need [Rust](https://rustup.rs) and [uv](https://docs.astral.sh/uv/getting-started/installation/).
Then:

```sh
git clone https://github.com/vglazer/siann
cd siann
uv sync --group dev             # build the package, Rust extension included, with the test dependencies
uv sync --group bench           # or with the benchmarks' dependencies too (FAISS, PyTorch, h5py)
```

uv rebuilds the Rust extension (`siann._cpu`, compiled by maturin, the tool that packages Rust code as a
Python module) whenever its sources change.

## Tests and linting

```sh
uv run python -X warn_default_encoding -m pytest   # Python tests (conftest: siann's missing encodings fail)
uv run --only-group lint ruff check .                                          # lint the Python code
for c in siann siann-py; do (cd crates/$c && cargo fmt --check && cargo clippy --release --all-targets -- -D warnings); done
(cd crates/siann && cargo test --release)                                       # the Rust engine's tests
```

CI runs the tests and the Rust checks on Linux and Windows, and ruff on Linux. macOS has no CI job: the GPU backend runs only on Apple
silicon, GitHub's Mac runners lack a usable GPU and have failed to start jobs, so everything runs locally on a Mac
before each release (below). A further job runs the PyTorch backend's and the TPU's code paths on
PyTorch's CPU device through Triton's and Pallas's interpreters (`test_backends.py`, `test_tpu.py`). The NVIDIA graph
search's tests (`test_torch_nvidia.py`) are not run in CI: an interpreter checks a kernel's logic, not how it runs on
a GPU, so they run on a real NVIDIA GPU before a kernel change counts as done and before each release. On a Mac,
the same tests run through Triton's interpreter in a Linux container (Triton publishes Linux wheels alone) with
`scripts/container_tests.sh --minutes N [-n W] [pytest arguments]`: the tests spread over the container's cores, each
line stamped with the time of day, a timeout of three times the estimate applied inside the container, the
container's view of the checkout and its build of siann checked first (its header says how to set the container up).
The interpreter is slow, and a sanity check only: run the tests a change touches (`-k`), not the whole file. The encoding flags make any text read or written
without a named encoding an error, so always pass `encoding="utf-8"`.

**The x86-64 wheels, debugged on a Mac with Apple silicon.** CI's runners are the check (real x86-64 CPUs); for
investigating or trying a fix without a CI round, two scripts build siann from the checkout as the release builds the
x86-64 wheels and run the smoke test and `kernel_coverage.py`'s CPU backend under emulation, which reaches AVX2 but
not AVX-512: `scripts/qemu_x86.sh` for Linux (Docker, QEMU's user-mode emulator) and `scripts/windows_vm.sh` for
Windows (a Windows 11 on ARM VM in UTM, Windows' own x86-64 emulation; its header says how to set the VM up; the
OpenBLAS it links is the release's own build, from the workflow `openblas_windows.yml`, run by hand when OpenBLAS's
version or build script changes). Each takes a few minutes; for correctness, never timings.

**FAISS in tests computes in a process of its own.** FAISS is not a test dependency (siann reads its files itself);
the tests that compare with FAISS skip without it. Its computations (searching, adding, training, building an index)
start FAISS's OpenMP runtime, which aborts the whole test run on macOS once PyTorch's has started in the same process,
so a test runs them in a subprocess, through `test_hnsw.py`'s `faiss_search` and `faiss_vectors`. Reading a FAISS
file or an index's structure starts neither and may stay in the test's process. `test_faiss_in_tests.py` enforces it
on every platform.

The CPU checks hold siann to ordinary NumPy (`matmul`, through whatever BLAS NumPy links), which siann's CPU search
stands in for. BLAS libraries have had faults (OpenBLAS's AVX-512 kernels in its Windows builds overran a buffer:
wrong products, then crashes), so a failure on L2, the inner product or cosine is cross-checked without a BLAS,
`siann._reference.distances_einsum`, before siann is blamed; the coverage's failure report says so.

After any change to a kernel, also run every kernel and index against NumPy's exact search:

```sh
cd benchmarks && uv run --group bench python check_kernels.py
```

It stops with status 1 and every thread's traceback if one of its shapes runs for more than 5 minutes (each
takes seconds): a Metal kernel whose compile time grows steeply with a compile-time constant such as k stalls in
Apple's compiler (`MTLCompilerService`) rather than giving a wrong result. Stopping the script does not stop the
compiler: `pkill -x MTLCompilerService` does, and macOS starts it again when needed.

## Scripts

```sh
uv run --group dev python examples/make_quickstart.py   # rebuild and run the quickstart notebook
uv run --group dev python examples/make_figures.py      # redraw the README's figures
```

The quickstart notebook is generated by `examples/make_quickstart.py`: edit the script and rerun it rather
than editing the notebook; a test fails if they differ. The scripts behind [BENCHMARKS](BENCHMARKS.md) are
in `benchmarks/`, run from there with `uv run --group bench python <script>`; its
[README](benchmarks/README.md) groups them by purpose. A script that compares timings times its candidates
together with `benchmarks/timing.py`'s `interleaved` (rounds, every candidate in each, the order reversed every
other round, the same inputs for every candidate within a round); `python/tests/test_benchmark_timing.py` fails
on a timed script that does not, outside its lists of single measurements and older scripts.

## Releases

The version is set in one place, `crates/siann-py/Cargo.toml`, which maturin also uses for the Python
package. CI cannot run the GPU code, so before a release run on a Mac with Apple silicon, with the optional
packages installed so that the plug-in and PyTorch tests run too:

```sh
uv sync --group dev --group bench
uv run python -X warn_default_encoding -m pytest    # the GPU tests run here, not in CI
cd benchmarks && uv run python check_kernels.py                                 # every kernel, k up to 64
# the whole grid at full size: the CPU against siann's NumPy reference, then Apple's GPU against the CPU (4 minutes each)
for b in cpu apple; do uv run python -u kernel_coverage.py run --backend $b && uv run python -u kernel_coverage.py merge --backend $b; done
uv run python -u kernel_coverage.py record --backend apple   # Apple's kernel files verified: results/gpu_verified.json
```

All must pass, with no Apple GPU, MLX, PyTorch or plug-in test skipped (the coverage runs from a frozen commit: they find what
nobody reran since the code changed, as 4.0.1's check found three scripts broken by a rename; the same CPU check runs
in the Linux containers, `scripts/container_tests.sh --coverage cpu` and `scripts/qemu_x86.sh`, and in CI at small size; the NVIDIA tests skip on a Mac; the
release rehearsal runs NVIDIA's code path through Triton's interpreter: create the release from the rehearsed commit, or from one that differs from it only in the release machinery, below). Then commit the new version and push;
create the GitHub release as a draft at that commit, its tag `v` followed by the version
(`gh release create v0.1.0 --draft --target <commit>`); build the macOS wheel on the Mac and attach it
(`python scripts/local_wheel.py build --release v0.1.0`: from a clean copy of the commit, smoke-tested on Python 3.12
and 3.14, attached with a record of its commit and hash); then publish the draft. The release workflow
(`.github/workflows/release.yml`) checks that the tag matches the version, runs CI (unless a CI run or a rehearsal,
below, already passed it on the same code), builds the Linux and Windows wheels (built packages, so that users need
no Rust compiler), checks the macOS wheel against its record (built from the commit released, at its version, as tested), and
checks the crate as crates.io would, before publishing anything:

| Platform | Wheel |
| --- | --- |
| Linux, x86-64 and ARM | manylinux: glibc-based distributions (most; not Alpine); x86-64 needs AVX2 |
| macOS, Apple silicon | macOS 11 or later; installs MLX, the GPU backend; built on the maintainer's Mac |
| Windows, x86-64 | needs AVX2 |

The x86-64 wheels are compiled for x86-64-v3, which requires AVX2 and FMA (Intel processors from Haswell,
2013, and AMD's from Excavator, 2015): that makes L1 and L-infinity search 1.8-2.0x faster than a build for
any x86-64 processor from 10 queries per search, and 1.1-1.2x on single queries, which memory bounds (`benchmarks/x86_cpu.py` on GitHub's runners, `x86_cpu_linux_x86_64_baseline.txt` and `x86_cpu_linux_xeon_baseline.txt`). On an older processor, `import
siann` raises an ImportError saying so (`siann._build`, checked before the Rust extension loads), and
`pip install --no-binary siann siann` builds siann for that machine from the source distribution.

and a source distribution, and smoke-tests each (`scripts/smoke_test.py`: exact search by every metric
against NumPy, an IVF and a graph reaching their recall targets, the graph search's early termination, a save and
load) on its own platform on Python 3.12
and 3.14. The wheels are abi3, built against Python's stable interface, so one wheel per platform serves
every Python from 3.12 on. The workflow then publishes to PyPI through trusted publishing: PyPI accepts
packages from this workflow without a stored token.

After it publishes, check the published package, not only the wheels the workflow built: install `siann==VERSION`
from PyPI into a fresh environment on macOS and on Linux, and from outside the repository's `python/` folder run
`SIANN_EXPECT_BLAS=1 python scripts/smoke_test.py`; and check that crates.io lists the version. If PyPI has it
but crates.io does not, run the workflow by hand with `crate_tag` set to the release's tag (for example
`v4.0.0`): it publishes that tag's crate and nothing else, once PyPI has the version.

To rehearse, choose a development number N (a time such as 202612271800 is unique), build the macOS wheel with it
(`python scripts/local_wheel.py build --release rehearsal-VERSION.devN --dev N`, which creates that draft release),
and run the workflow by hand (Actions, Release, Run workflow) with publish "testpypi", wheels "all", dev N and
mac_wheel_release `rehearsal-VERSION.devN`: it does the same, but publishes to TestPyPI as `VERSION.devN`, since an
index accepts each version only once; delete the draft afterwards. A rehearsal is needed where it can find what the
release cannot: when the release workflow, the packaging or the build changed since the last release, or when a
notebook needs a build (a notebook's development build, wheels "linux-x86_64", takes the run number and needs no macOS
wheel). `scripts/gpu_session.py NOTEBOOK` runs a GPU session from main's pushed head: that build, the notebook
generated for it, the run on Kaggle started at once (`scripts/kaggle_run.py`; `--by-hand` to run it yourself), the
commit's CI watched meanwhile; the notebook is committed after CI passes, since pushing it would cancel that run.

The tests run once per commit. A release, or a rehearsal with wheels "all", skips CI's tests when a CI run or a
rehearsal already passed every test job on its commit, or on an ancestor that differs from it only in the release
machinery (`release.yml`, `retry.yml` and `scripts/ci_runs.py`); if the commit's own CI run is still going, it
waits for it, so a rehearsal can be started right after the push. `scripts/ci_runs.py tested`, the workflow's first
job, decides and writes what it found to the run's summary; without such a run, or if the lookup fails, the
workflow runs the tests. When a CI or release run fails only because GitHub canceled jobs it never gave a runner
(no runner, no steps, canceled after 15 minutes), `retry.yml` reruns them once (`scripts/ci_runs.py retry`); a
run with any real failure is left alone. A test that writes a shell-script stand-in (text starting `#!`) must skip
on Windows, which has no POSIX shell; `python/tests/test_stand_ins.py` refuses one that does not.

## Building from source

Where no wheel fits (an x86-64 processor without AVX2, a Mac with an Intel processor, another platform), build siann
from the source distribution, which needs a Rust toolchain:

```sh
pip install --no-binary siann siann
```

siann is built and tested with Rust 1.100.0 (`rust-toolchain.toml`, which the source distribution carries, so a
toolchain installed with [rustup](https://rustup.rs) switches to that version for the build). The crate states 1.88
as its minimum, but no version before 1.100.0 is tested: with another toolchain, use 1.100.0. Except on macOS
(Accelerate), such a build links no BLAS: exact L2 and inner product search and the IVF's coarse step run on siann's
own Rust code instead of OpenBLAS. Builds from source are untested.

## Consistency

siann is meant to behave the same on every platform, backend and plug-in, and a change to it keeps it so:

- **By default, the same answer everywhere, up to rounding.** The same call on the same data gives the same graph,
  kind of index, stopping rule and neighbors, up to near-ties. A platform may be faster or slower; it may lack a
  capability, and then the work runs where it can, with the same answer; its arithmetic may round differently (a
  different BLAS, a different summation order). It does not answer differently by default to gain speed: such a
  difference is made only as a deliberate, stated exception.
- **After tuning (`tune=True`, `index.tune()`), answers may differ between machines**, since tuning chooses what is
  fastest on each (the stopping rule, the scan and so the graph, the routes); recall still meets the target, the plan
  says what tuning chose, and a saved index keeps its choices.
- **What shapes the index is decided the same way everywhere** (the graph and its degree, the kind of index, the
  widths, the stopping rule); only what changes how fast a search runs (routes, threads, the BLAS's cutoff) depends
  on the machine. A new default for the former lands on every platform at once.
- **Platforms, backends and plug-ins are treated alike:** every backend runs siann's own kernels the same way,
  defaults do not depend on which optional packages are installed, and a plug-in's saved graphs are read by siann
  itself, without the plug-in installed.

Where siann differs today:

- By design: macOS's wheels call Accelerate for the BLAS, the others a bundled OpenBLAS (rounding only); a TPU runs
  exact search alone, by L2, cosine and inner product, k up to 128; a plug-in's own build and search run only where the plug-in
  does; the default routes use a GPU or TPU where one is present, and a GPU's approximate path (its own graph search,
  float16 IVF lists) can return other neighbors than the CPU's at the same recall target (the float16 lists: the 10
  nearest differ for 0-0.6% of queries, recall within 0.0004, nprobe the same or 1-2% apart, on SIFT1M, GloVe-100,
  Music-100 and DBpedia, `benchmarks/ivf_lists_float16.py`); the graph builder's
  default neighbor scan is the GPU's where it is faster (NVIDIA; Apple's GPU from 768 dimensions), whose float16 lists
  leave about 0.1% of the links different from the CPU's scan, with the same widths and recall
  (`benchmarks/knn_scan_graphs.py`).

## Code layout

```mermaid
flowchart TB
    user(["Python: NumPy vectors and queries"])

    subgraph api["siann.Index"]
        idx["_index.py: the API, the plan, exact routing"]
        ivfp["_ivf.py: the IVF, calibration, measured routing"]
        graphp["_graph.py, _graph_build.py: the graph"]
        prof["_cpu_choices.py: the machine's choices index.tune() measures"]
    end

    subgraph gpu["GPU backend: MLX (or PyTorch, the same kernels)"]
        kern["_metal.py, mlx_kernels.py, graph_metal.py<br/>custom Metal kernels:<br/>tiled L1 and L-infinity, two-stage top-k, graph search"]
        ivfg["ivf_mlx.py<br/>IVF: query-major and list-major scans"]
    end

    subgraph cpu["CPU"]
        rust["siann._cpu, Rust through PyO3<br/>Core: the engine (siann::Index): exact search, the IVF (float32 or uint8 lists), the graph; every CPU search, and the ranking of every search<br/>optimize_graph, extend_graph, graph_candidates: graph build"]
        blas["BLAS called from Rust<br/>Accelerate (macOS), OpenBLAS (Linux, Windows):<br/>exact L2 and inner product, the IVF's coarse step"]
    end

    user --> idx
    idx --> ivfp
    ivfp --> graphp
    graphp --> rust
    graphp --> kern
    graphp -- "build, GPU search on NVIDIA" --> cuvs(["cuVS (optional plug-in)"])
    idx --> prof
    idx --> kern
    idx --> rust
    idx --> blas
    ivfp --> ivfg
    ivfp --> rust
    ivfg --> kern
    blas -- "products, read in place" --> rust
```

| File | What it holds |
| --- | --- |
| `python/siann/_index.py` | `siann.Index`: building, searching, the plan, exact routing |
| `python/siann/_ivf.py` | The IVF behind `Index(recall=)`: calibration, the timed choice against exact search, measured routing |
| `python/siann/_graph.py`, `_graph_build.py` | The graph index: built by siann's own builder or a plug-in (cuVS), or imported (`Index.from_cagra`, its links kept where their number is one of siann's degrees; `Index.from_hnsw`, layer 0 as built with HNSW's upper layers); grown at each merge by siann's extend; searched on the CPU, and on the GPU by siann's own search or the plug-in's |
| `crates/siann/src/index.rs`, `npz.rs` | The crate's serving API: an index file read (its zip of NumPy arrays and JSON metadata) and searched on the CPU by the same paths the Python package calls |
| `python/siann/_cuvs.py` | cuVS as a plug-in: its CAGRA build and search, and its CAGRA file format, read and written |
| `python/siann/_faiss.py` | FAISS's HNSW graphs (`IndexHNSWFlat`), read for `Index.from_hnsw` from FAISS's file format with NumPy alone: the vectors, layer 0's links and the upper layers |
| `python/siann/graph_metal.py` | Graph search on Apple's GPU: siann's Metal beam search (in `_metal.py`), on MLX and PyTorch MPS |
| `python/siann/_cpu_choices.py` | the machine's choices `index.tune()` measures, and their defaults: exact search's GPU threshold, a split query's threads and pieces, the BLAS's batch size |
| `python/siann/_memory.py` | The GPU memory budget, MLX's cache cap and whether an index fits on the GPU |
| `python/siann/_pace.py` | GPU calls sized by time: at most half a second each, by the rate measured |
| `python/siann/_backends.py` | The GPU backends (MLX, PyTorch on MPS or CUDA) behind the same operations |
| `python/siann/_reference.py` | siann's search methods in plain NumPy (exact search, the IVF, the CPU graph search with its rules and HNSW's descent), step for step, so that they find what siann finds: the reference the tests and `benchmarks/kernel_coverage.py` check siann's CPU against; internal and slow, never a way to search |
| `python/siann/triton_kernels.py` | Exact search on NVIDIA GPUs: the Triton selection and L1/L-infinity kernels |
| `python/siann/triton_graph.py` | Graph search on NVIDIA GPUs: the Triton beam search |
| `python/siann/ivf_triton.py` | The IVF on NVIDIA GPUs: the Triton scan |
| `python/siann/_build.py` | The check run before the Rust extension loads: the processor's features |
| `python/siann/kmeans.py`, `ivf_build.py` | siann's k-means and the IVF's lists, built once for every backend |
| `python/siann/_metal.py` | The Metal kernels' text, shared by both GPU backends: the two-stage top-k, the tiled L1 and L-infinity kernel, the IVF scans |
| `python/siann/mlx_kernels.py`, `exact_mlx.py` | Exact search on MLX: the kernels compiled from `_metal`, fused L2, the top-k, a tile of queries at a time |
| `python/siann/ivf_mlx.py` | The GPU IVF: query-major and list-major scans, float16 and uint8 lists |
| `python/siann/torch_kernels.py`, `ivf_torch.py` | The same kernels on PyTorch MPS |
| `crates/siann/` | The engine, a Rust crate with no Python types: the metrics (`metric.rs`), list storage (`elem.rs`), the blocked layout, distance loops and top-k (`kernels.rs`), exact search (`flat.rs`), the IVF (`ivf.rs`), the graph's search (`graph.rs`) and build (`graph_build.rs`), ranking BLAS products (`products.rs`), and scoring, ranking, merging and bookkeeping (`ops.rs`); its only `unsafe` code in `blas.rs` (the BLAS calls) and `half.rs` (float16 conversion by the processor's instruction); tested by `cargo test` (`tests.rs`) |
| `crates/siann-py/` | The Python bindings, `siann._cpu`: `Core` (the engine's `siann::Index`, the one way the package searches), the graph build's functions, and a few kernels the benchmarks call directly (`exact_blas`, `L2TopK`) |
| `benchmarks/check_kernels.py` | Every kernel and index against NumPy's exact search |
| `benchmarks/` | The benchmarks against FAISS, their raw output in `results/` |

On the CPU, Python is only the binding: every search and build step runs in the Rust crate. There is no Rust core
between Python and the GPU: a GPU backend goes from Python to Metal directly. The
Python package lives in `python/siann/`, and maturin (the tool that builds Rust extensions for Python)
compiles the Rust crate into it as `siann._cpu`; `pyproject.toml` at the top of the repository ties the
two together. FAISS appears only in the benchmarks.
