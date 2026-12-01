# siann

[![CI](https://github.com/vglazer/siann/actions/workflows/ci.yml/badge.svg)](https://github.com/vglazer/siann/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/siann)](https://pypi.org/project/siann/)
[![crates.io](https://img.shields.io/crates/v/siann?label=crates.io)](https://crates.io/crates/siann)
[![Documentation](https://img.shields.io/readthedocs/siann/latest)](https://siann.readthedocs.io)

**Fast nearest-neighbor search on any CPU and on Apple and NVIDIA GPUs, with few dependencies. It measures your
data and machine, chooses how to search, and says why.** Do your research on a Mac, build graphs on an NVIDIA GPU,
and serve them from a Rust service on any CPU: the same index, the same neighbors.

- **Fast.** Against FAISS on the same hardware: exact search on a Mac's GPU 2.7-6.0 times as fast for L2 and
  cosine, 18-25 times for L1; approximate search on a Mac, at the same recall, single queries 1.3-4.7 times FAISS's
  HNSW (0.96 times on 1,536-dimension embeddings at recall 0.95) and large batches 2.0-7.6 times; on an NVIDIA T4,
  siann's IVF 1.4-3.1 times FAISS's GPU IVF and its graph search 1.3-3.0 times. Where FAISS is faster, [How it
  compares](#how-it-compares) says so.
- **Universal.** Exact search, an IVF and CAGRA graphs (a graph index designed for GPUs), by L2, cosine, inner
  product, L1 and L-infinity, on any CPU (Linux, macOS and Windows; x86-64 and ARM), on Apple's GPU and on
  NVIDIA GPUs, with the same methods and the same neighbors up to near-ties: every path is siann's own code
  (Rust on the CPU, Metal on Apple's GPU, Triton on NVIDIA's). AMD GPUs should work in principle, through
  PyTorch's ROCm builds and Triton's AMD backend running the same kernels, but are untested. An index saved on
  one machine loads on any other, in Python or in Rust through the [siann crate](crates/siann/README.md),
  which finds the same neighbors as Python's CPU search.
- **Convenient.** A Python API over NumPy arrays. Give a recall target and siann calibrates how deep to search,
  picks the method and, for each batch size, the device, from timings on your data and machine; `index.plan`
  says what it chose, and every choice can be overridden. The target holds on average for queries like the
  calibration sample: pass representative `calibration_queries=` and check recall where it matters.
- **Few dependencies.** NumPy, MLX and PyTorch, and nothing else: no FAISS, no CUDA toolkit or compiler.
  siann's GPU kernels are compiled as it runs, by MLX and PyTorch's MPS backend on Apple's
  GPU and by Triton (which comes with PyTorch's CUDA builds) on NVIDIA's; on the CPU it is Rust inside its
  wheels, with a BLAS (a library of matrix routines) that the Rust code calls for matrix multiplies: on a Mac
  Apple's Accelerate, part of macOS; on Linux and Windows a single-threaded OpenBLAS built into the wheels. MLX installs with siann on Apple silicon; PyTorch is needed
  only for NVIDIA GPUs. The Rust crate needs only rayon and serde_json.

**Scope.** siann searches dense vectors in memory on one machine, up to tens of millions of vectors. It has no
compressed indexes and no filtering by metadata; for collections far larger than memory, or filtered search, FAISS
or a vector database fits better.

Start with the [quickstart notebook](https://github.com/vglazer/siann/blob/main/examples/quickstart.ipynb).

![One query (an orange dot) among 600 points, and its 25 nearest by three metrics, found by siann: under L2 they fill a circle around the query, under L1 a diamond, under L-infinity a square](https://raw.githubusercontent.com/vglazer/siann/main/assets/metrics.png)

*One query's 25 nearest points by Euclidean (L2), Manhattan (L1) and Chebyshev (L-infinity) distance.*

## Install

```sh
uv add siann            # or: pip install siann
```

Python 3.12 or later. siann runs on the CPU on Linux, macOS and Windows, and on the GPU too on Macs with Apple
silicon, where it installs [MLX](https://github.com/ml-explore/mlx), Apple's array framework; with
[PyTorch](https://pytorch.org) installed, it also searches on an NVIDIA GPU (`backend="torch"`: exact search, the IVF
and graphs). Wheels (built packages) cover Linux on x86-64 and ARM, macOS on Apple silicon and Windows on x86-64;
the x86-64 ones need a processor with AVX2 (Intel from 2013, AMD from 2015), and
`pip install --no-binary siann siann` builds from source elsewhere, with a [Rust](https://rustup.rs) toolchain.

## Python

```python
import numpy as np

import siann

xb = np.random.default_rng(0).standard_normal((100_000, 128), dtype=np.float32)
xq = np.random.default_rng(1).standard_normal((1_000, 128), dtype=np.float32)

index = siann.Index(xb, metric="cosine")     # exact; or "l2", "l1", "linf", "ip"
res = index.search(xq, k=10)                 # res.indices, res.scores: (1000, 10) each, best first
print(index.plan)                            # what siann chose, and why

approx = siann.Index(xb, metric="cosine", recall=0.95, calibration_queries=xq)  # approximate
ids = approx.add(xq)                         # add vectors; searches return their ids
approx.remove(ids[:10])                      # remove them by id
approx.save("approx.siann")                  # siann.Index.load("approx.siann"), on any machine
```

Scores are each metric's natural value: the distance for L2 (not squared), L1 and L-infinity, the similarity for
cosine and inner product. Every choice can be overridden: `kind="exact"`, `"ivf"` or `"graph"`, `device="cpu"` or
`"gpu"`, for one search `nprobe=` (the IVF's depth), `ef=` (the graph's width) or `path=` (the device and method,
one of `index.paths`), `backend="torch"` for PyTorch instead of MLX (on Apple's GPU or an NVIDIA one), and a profile
from `siann.tune` ([TUNING](TUNING.md)). The API is what `siann` exports, documented in the [API
reference](https://siann.readthedocs.io); its modules are internal.

## Rust

Serve a saved index from a Rust service with the [`siann`](https://crates.io/crates/siann) crate, which needs
Rust 1.88 or later. Add it with `cargo add siann`; its API is documented on [docs.rs](https://docs.rs/siann). It
loads the file `index.save` wrote and searches it on the CPU, with the same neighbors and scores as the Python
package's search on the CPU: each batch on the path the index routes its size to, at the calibrated widths.
Building stays in Python, on whatever hardware builds fastest.

```rust
// in Python: siann.Index(xb, "cosine", recall=0.95).save("approx.siann")
let index = siann::Index::load("approx.siann")?;
let queries = vec![0.1f32; 100 * index.dim()];                  // 100 queries, row by row
let found = index.search(&queries, 10)?;                         // each query's 10 nearest, best first
let exact = index.search_with(&queries, 10, siann::Method::Exact)?;
println!("{:?} {:?}", &found.ids[..10], &found.scores[..10]);
```

## What siann chooses for you

- **How hard to search.** A recall target is calibrated when the index is built: the fewest IVF lists to scan
  and the narrowest graph search that reach it on a sample of queries (`calibration_queries=`, or the index's
  own vectors). It holds on average for queries like the sample: on new queries recall lands within a few
  thousandths of the target either way (1,000 calibration queries carry about 0.006 of sampling noise), and
  calibrating on the index's own vectors falls 0.005-0.01 short when the queries differ from them.
  `search(..., nprobe=)` sets the IVF's depth for one search.
- **Which method, on which device, for each batch size.** Every path, exact search included, is timed at batch
  sizes from 1 to 4,096 when the index is built, and each search takes the fastest for its size: typically
  the graph on the CPU for single queries and small batches, the GPU for large ones.
- **Graphs on any machine, by any metric.** siann builds and searches its own graphs (CAGRA graphs) on the CPU
  and the GPU, on Linux and Windows too, for L1 and L-infinity as well: by L1 on SIFT1M, 6.2 times siann's IVF at
  recall 0.95. A graph built on one machine is searched on another at the width calibrated for it. A graph that
  cannot reach the target is declined.
- **As the index changes,** it merges added vectors, recalibrates, re-clusters, and switches methods once
  another is faster (a graph index rebuilds its graph at each merge, so for a collection that changes often
  `kind="ivf"` keeps merges cheap); it can start empty, keep your own ids, and be searched from several threads
  while it changes.

GPU searches stay within a memory budget, and an index too large for the GPU stays on the CPU
([IMPLEMENTATION](IMPLEMENTATION.md) explains each choice).

## How it compares

[FAISS](https://github.com/facebookresearch/faiss) (Meta), the standard for similarity search, is the benchmark to
beat, on the CPU and on the GPU. Queries per second of siann divided by FAISS's on the same machine, above 1 where
siann is faster: exact search returning the same neighbors, approximate search at matched recall.
[BENCHMARKS](BENCHMARKS.md) has every measurement, siann's and FAISS's paths, and the scripts that reproduce them.

The Mac numbers are from a dedicated Apple M3 Max; the NVIDIA numbers from a Tesla T4 rented on Kaggle. On Linux
and Windows siann is tested on every commit; BENCHMARKS has Linux measurements too, from GitHub's shared 4-CPU
runners, which are noisier.

**On a Mac** (an Apple M3 Max, FAISS 1.16):

| Search | 1 query | 100 queries | Large batches |
| --- | --- | --- | --- |
| GPU exact, L2 and cosine | | **2.7-2.9x** | **5.6-6.0x** |
| GPU exact, inner product | | **2.7x** | **3.5x** |
| GPU exact, L1 | | | **18.5-25x** |
| GPU exact, L-infinity | | | **49x** |
| SIFT1M, recall 0.95 | **1.30x** (CPU graph) | 0.91x (CPU graph) | **5.77x** (GPU graph) |
| SIFT1M, recall 0.99 | **1.64x** (CPU graph) | **1.20x** (CPU graph) | **6.59x** (GPU graph) |
| Music-100, recall 0.95 | **1.29x** (CPU IVF) | **1.10x** (CPU graph) | **4.85x** (GPU graph) |
| Music-100, recall 0.99 | **3.59x** (CPU IVF) | **2.34x** (CPU graph) | **4.74x** (GPU IVF) |
| GloVe, recall 0.95 | **4.73x** (CPU IVF) | **3.61x** (GPU IVF) | **7.58x** (GPU IVF) |
| GloVe, recall 0.99 | **2.14x†** (CPU IVF) | **2.53x†** (GPU IVF) | **3.41x†** (GPU IVF) |
| DBpedia, recall 0.95 | 0.96x (CPU graph) | **1.63x** (GPU graph) | **2.00x** (GPU IVF) |
| DBpedia, recall 0.99 | **1.73x** (CPU graph) | **1.65x** (CPU graph) | **2.26x** (GPU IVF) |

In brackets, the device and method siann searched by. Large batches: 9,000 queries for approximate search, 10,000
for exact L2, cosine and inner product, 1,000 for L1 and L-infinity. FAISS's side: for exact search its faster flat
index (its CPU, or its GPU through Metal); for approximate search its HNSW (a graph index) on the CPU, its fastest
variant (byte vectors on SIFT, float16 on DBpedia), its GPU IVF being no faster at matched recall in any case
measured. † FAISS's HNSW reaches at most 0.959 on GloVe (efSearch 1,024), siann 0.989-0.990: there siann is faster
at higher recall.

**On an NVIDIA GPU** (a Tesla T4, FAISS 1.14, both on the GPU; 200,000 vectors of 128 dimensions):

| Search | Batches of 100 | Batches of 1,000 |
| --- | --- | --- |
| Exact, L1 and L-infinity | **1.12-1.14x** | **1.39-1.41x** |
| Exact, L2 | 0.64x | **1.05x** |
| Exact, inner product and cosine | 0.73-0.75x | 0.88-0.92x |
| IVF, recall 0.95 / 0.99 | **1.44x** / **2.16x** | **2.79x** / **3.11x** |
| Graph, recall 0.95 / 0.99 | **1.29x** / **1.94x** | **1.89x** / **2.95x** |

Exact search on Gaussian vectors against FAISS's GPU brute force; approximate search on SIFT's first 200,000
against FAISS's GPU IVF (`GpuIndexIVFFlat`) with as many lists, at the recall siann's target reached.

## Documentation

| Document | What it covers |
| --- | --- |
| [Quickstart notebook](https://github.com/vglazer/siann/blob/main/examples/quickstart.ipynb) | Every feature, hands-on |
| [IMPLEMENTATION](IMPLEMENTATION.md) | How siann chooses, the search methods, the kernels, where other libraries are faster |
| [TUNING](TUNING.md) | What siann measures, on what, and how to measure it on your own queries, data and hardware |
| [BENCHMARKS](BENCHMARKS.md) | Every measurement, with the scripts that reproduce them |
| [BACKENDS](BACKENDS.md) | MLX and PyTorch, the frameworks `backend=` chooses for GPU work (on Apple's GPU and NVIDIA's): what each offers, and their pitfalls |
| [PLUGINS](PLUGINS.md) | Optional libraries siann can build and search its graphs with, and how their graphs travel |
| [DATASETS](DATASETS.md) | SIFT1M, GloVe-100, Music-100, DBpedia OpenAI and Gaussian vectors |
| [CHANGELOG](CHANGELOG.md) | What each release changed |
| [DEVELOPMENT](DEVELOPMENT.md) | Building, testing and releasing |
| [API reference](https://siann.readthedocs.io/en/latest/API/) | Every public class, method and function |

These pages are also at [siann.readthedocs.io](https://siann.readthedocs.io).

## License

MIT ([LICENSE](https://github.com/vglazer/siann/blob/main/LICENSE))
