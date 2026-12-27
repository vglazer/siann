# siann

[![CI](https://github.com/vglazer/siann/actions/workflows/ci.yml/badge.svg)](https://github.com/vglazer/siann/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/siann)](https://pypi.org/project/siann/)
[![crates.io](https://img.shields.io/crates/v/siann?label=crates.io)](https://crates.io/crates/siann)
[![Documentation](https://img.shields.io/readthedocs/siann/latest)](https://siann.readthedocs.io)

![One query (an orange dot) among 600 points, and its 25 nearest by three metrics, found by siann: under L2 they fill a circle around the query, under L1 a diamond, under L-infinity a square](https://raw.githubusercontent.com/vglazer/siann/main/assets/metrics.png)

*One query's 25 nearest points by Euclidean (L2), Manhattan (L1) and Chebyshev (L-infinity) distance.*

**Nearest-neighbor search, and a platform for studying graph search, on any hardware.** siann builds CAGRA graphs,
or takes HNSW graphs from FAISS and CAGRA graphs from cuVS (and writes any of them back in either library's format),
and searches them with one engine, so graphs and search methods can be compared apart; its searches stop once their answer has settled, which neither FAISS nor cuVS can do.
An HNSW graph you built with FAISS, served by siann, searches 1.9-5.4 times as fast as through FAISS at the same
recall. CPUs, Apple and NVIDIA GPUs, Google's TPUs.

Start with the [quickstart notebook](https://github.com/vglazer/siann/blob/main/examples/quickstart.ipynb).

## What siann chooses for you

- **When a graph search stops:** at a width calibrated to your recall target, or earlier by one of two published
  rules, Adaptive Beam Search (once the next candidate lies well beyond the nearest found) or Terminus (once the
  nearest found, down to some rank, stop changing; Patience in Proximity is its simplest case), kept where it pays
  ([IMPLEMENTATION](IMPLEMENTATION.md#graph-approximate-search)). Adaptive Beam Search searches GloVe-100 1.5 times
  as fast (1.6 times on FAISS's HNSW graph of it) and NYTimes-256 1.7 times; on easy data neither is kept. `stop=`
  chooses a rule or fixes its settings ([TUNING](TUNING.md)).
- **How deep to search:** calibrated to your recall target on a sample of your queries (`calibration_queries=`).
- **Which method and device for each batch size:** by default the graph on the CPU for single queries and small
  batches, the GPU for large ones; `index.tune()` measures your machine instead ([TUNING](TUNING.md#how-to-tune)).
- **When to adapt as the index grows:** it recalibrates as vectors are added and switches methods once another is
  faster.

Every choice can be overridden; [IMPLEMENTATION](IMPLEMENTATION.md) explains each one.

## Flexible, and still fast

Every search runs on siann's own kernels: Rust on the CPU, [Metal](https://developer.apple.com/metal/) on Apple's
GPU, [Triton](https://triton-lang.org) on NVIDIA's, [Pallas](https://docs.jax.dev/en/latest/pallas/) on Google's TPUs
(exact search). The Metal kernels run the same under MLX or PyTorch, and `backend="torch"` reaches all three
accelerators ([BACKENDS](BACKENDS.md)). Every metric (L2, cosine, inner product, L1, L-infinity) runs on every device,
and every method on the CPU and the GPUs (a TPU runs exact search, the rest on the host's CPU; the exceptions are
listed in [DEVELOPMENT](DEVELOPMENT.md#consistency)). Exact search finds the same neighbors on each, up to near-ties.
Approximate search reaches the same recall target on each, but a GPU's search can return other neighbors than the
CPU's; since by default large batches go to the GPU and small ones to the CPU, an approximate search's neighbors can
depend on the batch size (`path=` or `device=` fixes one path). The kernels are where
the speed comes from: with only the
frameworks' built-in operations, every GPU backend ran slower than FAISS on a CPU.

None of this costs speed. Against [FAISS](https://github.com/facebookresearch/faiss), siann's queries per second
divided by FAISS's (exact search with the same neighbors, approximate at the same recall), each library in its
fastest configuration, its own graph and storage included, except where a row says otherwise; L1 and L-infinity,
which most libraries treat as an afterthought, run up to 36 times as fast:

| Hardware | Search | siann against FAISS |
| --- | --- | --- |
| Apple M3 Max, CPU | Exact, every metric | **1.05-11.4x**, faster in every case |
| Apple M3 Max, CPU | Graph search, recall 0.95, against FAISS's HNSW built and stored at its fastest | **1.1-1.7x** |
| Apple M3 Max, CPU | Search of FAISS's own HNSW graph (`IndexHNSWFlat`), matched recall: siann's defaults; both reading float32 | **1.9-5.4x**; 1.2-2.3x |
| Apple M3 Max, GPU | Approximate, batches, against FAISS's GPU IVF (it has no GPU graph search) | **2.4-36x** |
| Apple M3 Max, GPU | Exact, L1 and L-infinity, batches, against FAISS's CPU (it has no GPU path for them) | **13-17x** and **30-36x** |
| Linux CPUs (4) | Graph, against FAISS's HNSW in its default build (efConstruction 40) | 0.95-1.49x |
| Linux CPUs (4) | Exact, L1 and L-infinity | **1.5-5.0x** and **14-36x** |
| NVIDIA T4 | Approximate, batches, against FAISS's GPU IVF | **1.3-3.1x** |
| NVIDIA T4 | Exact, L1 and L-infinity | **1.1-1.4x** |

cuVS does not run on a Mac, and neither FAISS nor cuVS on a TPU, where siann's exact search runs at 1.5-2.5 times
PyTorch's own and fits batches PyTorch's cannot ([BACKENDS](BACKENDS.md#pytorch-tpu)).
[BENCHMARKS](BENCHMARKS.md) has every case, including those where FAISS is faster (single queries on a GPU, exact
L2 on NVIDIA), and the scripts that reproduce them.

## Install

```sh
uv add siann            # or: pip install siann
```

Python 3.12 or later. On Macs, [MLX](https://github.com/ml-explore/mlx) comes with siann for Apple's GPU; with
[PyTorch](https://pytorch.org) installed, siann also searches on NVIDIA GPUs. Nothing else is needed: no FAISS (siann
reads its graph files itself), no CUDA toolkit, no compiler, and no OpenMP: siann's threads are its own, so it shares
a process with PyTorch, FAISS or anything else that uses OpenMP without the runtime clashes those cause each other.
The CPU engine is Rust inside the wheels, its BLAS built in.

| Platform | Support |
| --- | --- |
| macOS, Apple silicon | supported and tested: a wheel; the CPU and Apple's GPU |
| Linux, x86-64 | supported and tested: a wheel (needs AVX2: Intel from 2013, AMD from 2015); the CPU and NVIDIA GPUs |
| Linux, ARM | supported and tested: a wheel; the CPU |
| Google Cloud TPU VMs | experimental: `pip install "siann[tpu]"` adds the TPU backend ([BACKENDS](BACKENDS.md#pytorch-tpu)) |
| Linux, AMD GPUs (ROCm) | in principle (PyTorch's ROCm builds run Triton, which siann's NVIDIA path uses), untested: expect sharp edges |
| Windows, x86-64 | supported and tested: a wheel (needs AVX2); the CPU |

siann is tested with one set of versions, on every platform it is tested on and in the GPU sessions alike; installing siann
allows newer ones, which are untested:

<!-- tested versions: scripts/tested_versions.py writes this table; edit the files it reads -->
| | Tested with | Allowed |
| --- | --- | --- |
| Python | 3.13 (the whole test suite); 3.12 and 3.14 (each wheel's smoke test) | 3.12 or later |
| NumPy | 2.5.5 | 2.5.5 or later |
| MLX (Apple's GPU) | 0.32.4 | 0.32.4 or later |
| PyTorch (NVIDIA GPUs; Apple's GPU through MPS) | 2.14.1 (on NVIDIA its CUDA 13.0 build) | 2.14.1 or later |
| Triton (siann's NVIDIA kernels) | 3.8.0 (the one PyTorch 2.14.1 pins) | the one PyTorch pins |
| JAX, TorchTPU (Google's TPUs) | 0.12.1, 0.3.0 | 0.11 or later, 0.2 or later |
| cuVS (the NVIDIA plug-in) | 26.06 | one whose CAGRA files are format 5 or 6 (PLUGINS) |
| Rust (building from source) | 1.100.0 | 1.88 or later |
<!-- end of tested versions -->

Newer than tested is a gap, not a promise: siann's NVIDIA code is checked on real GPUs in Kaggle's sessions, whose
images run Python 3.13, and PyTorch 2.15 cannot be installed there with its Triton (it needs Triton 3.9, which has
no wheel for Python 3.13 on Linux). So every run of siann's, the Mac's and CI's included, holds Python at 3.13 and
PyTorch at 2.14.1, the newest set Kaggle can run, rather than test one set here and another there. Python 3.12 and
3.14 get each wheel's smoke test, not the whole suite; PyTorch 2.15 or later, and newer NumPy, MLX, JAX or TorchTPU,
are untested.

Elsewhere (an x86-64 processor without AVX2, a Mac with an Intel processor), `pip install --no-binary siann siann`
builds siann from source for that machine, with a [Rust](https://rustup.rs) toolchain
([DEVELOPMENT](DEVELOPMENT.md#building-from-source)); such builds are untested.

## Python

Build, study and tune an index in Python; serve the saved file from Rust ([below](#rust)), with the same engine.

```python
import numpy as np

import siann

xb = np.random.default_rng(0).standard_normal((100_000, 128), dtype=np.float32)
xq = np.random.default_rng(1).standard_normal((1_000, 128), dtype=np.float32)

index = siann.Index(xb, metric="cosine")     # exact; or "l2", "l1", "linf", "ip"
res = index.search(xq, k=10)                 # res.indices, res.scores (distances, or similarities), best first
print(index.plan)                            # what siann chose, and why

approx = siann.Index(xb, metric="cosine", recall=0.95, calibration_queries=xq)  # approximate
ids = approx.add(xq)                         # add vectors, even while searching; searches return their ids
approx.remove(ids[:10])                      # remove them by id
approx.save("approx.siann")                  # siann.Index.load("approx.siann"), on another machine too

graph = siann.Index(xb, "cosine", recall=0.95, kind="graph")    # stops each search early where that pays
stats = graph.graph_stats(xq, stop="none")                       # each search's work, here without a rule
found = graph.search(xq, 10, device="cpu", ef=64)                # override any choice for one search
hnsw = siann.Index.from_hnsw("hnsw.faiss", "cosine", recall=0.95)  # an HNSW graph FAISS built
cagra = siann.Index.from_cagra("graph.cagra", "cosine", recall=0.95)  # a CAGRA graph cuVS built
cagra.to_hnsw("graph.faiss")                     # the same graph for FAISS to search; to_cagra for cuVS
```

The [API reference](https://siann.readthedocs.io) lists every option; [PLUGINS](PLUGINS.md) covers graphs built
elsewhere (FAISS's HNSW graphs are searched as HNSW searches them, with the same results as FAISS at the same width)
and carrying graphs between libraries.

## Rust

The [`siann`](https://crates.io/crates/siann) crate (`cargo add siann`; Rust 1.88 or later, depending only on
rayon and serde_json; [docs.rs](https://docs.rs/siann)) loads the file `index.save` wrote and searches it on the CPU
as the Python package does: the same engine, so the same neighbors and scores.

```rust
// in Python: siann.Index(xb, "cosine", recall=0.95).save("approx.siann")
let index = siann::Index::load("approx.siann")?;
let queries = vec![0.1f32; 100 * index.dim()];                  // 100 queries, row by row
let found = index.search(&queries, 10)?;                         // each query's 10 nearest, best first
let exact = index.search_with(&queries, 10, siann::Method::Exact)?;
println!("{:?} {:?}", &found.ids[..10], &found.scores[..10]);
```

## Scope

siann searches dense vectors in memory on one machine, up to tens of millions of vectors. It has no compressed
indexes and no filtering by metadata; for collections far larger than memory, or filtered search, FAISS or a vector
database fits better.

## Documentation

| Document | What it covers |
| --- | --- |
| [Quickstart notebook](https://github.com/vglazer/siann/blob/main/examples/quickstart.ipynb) | Every feature, hands-on |
| [IMPLEMENTATION](IMPLEMENTATION.md) | How siann chooses, the search methods, the kernels, where other libraries are faster |
| [TUNING](TUNING.md) | What siann measures, on what, and how to measure it on your own queries, data and hardware |
| [BENCHMARKS](BENCHMARKS.md) | siann against FAISS: the measurements and the scripts that reproduce them |
| [BACKENDS](BACKENDS.md) | MLX and PyTorch, the frameworks `backend=` chooses for GPU work (on Apple's GPU and NVIDIA's): what each offers, and their pitfalls |
| [PLUGINS](PLUGINS.md) | Optional libraries siann can build and search its graphs with, graphs cuVS and FAISS built, and how they travel |
| [DATASETS](DATASETS.md) | SIFT1M, GloVe-100, Music-100, DBpedia OpenAI, NYTimes-256, GIST-960 and Gaussian vectors |
| [CHANGELOG](CHANGELOG.md) | What each release changed |
| [DEVELOPMENT](DEVELOPMENT.md) | Building, testing and releasing |
| [API reference](https://siann.readthedocs.io/en/latest/API/) | Every public class, method and function |

These pages are also at [siann.readthedocs.io](https://siann.readthedocs.io).

## License

MIT ([LICENSE](https://github.com/vglazer/siann/blob/main/LICENSE))
