# siann

[![CI](https://github.com/vglazer/siann/actions/workflows/ci.yml/badge.svg)](https://github.com/vglazer/siann/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/siann)](https://pypi.org/project/siann/)
[![crates.io](https://img.shields.io/crates/v/siann?label=crates.io)](https://crates.io/crates/siann)
[![Documentation](https://img.shields.io/readthedocs/siann/latest)](https://siann.readthedocs.io)

![One query (an orange dot) among 600 points, and its 25 nearest by three metrics, found by siann: under L2 they fill a circle around the query, under L1 a diamond, under L-infinity a square](https://raw.githubusercontent.com/vglazer/siann/main/assets/metrics.png)

*One query's 25 nearest points by Euclidean (L2), Manhattan (L1) and Chebyshev (L-infinity) distance.*

**Fast nearest-neighbor search for dense vectors, on the CPU (Linux, macOS and Windows) and on Apple and NVIDIA
GPUs. siann measures your data and machine, chooses how to search, and says why.**

- **Fast.** Against FAISS on the same hardware: on a Mac, exact search in batches 2.3-39 times as fast, depending on
  the metric, and approximate search at the same recall 1.3-4.7 times FAISS's HNSW for single queries and 2.0-7.6
  times for large batches; on an NVIDIA T4, siann's IVF and graph 1.3-3.1 times FAISS's GPU IVF in batches.
  [How it compares](#how-it-compares) has every case, including those where FAISS is faster.
- **The same everywhere.** Exact search, an IVF and CAGRA graphs (a graph index designed for GPUs), by L2, cosine,
  inner product, L1 and L-infinity, each in siann's own code on every device: Rust on the CPU (Linux, macOS and
  Windows; x86-64 and ARM), Metal on Apple's GPU, Triton on NVIDIA's. Every device finds the same neighbors, up to
  near-ties, and an index saved on one machine loads on another, in Python or in a Rust service. AMD GPUs should
  work through PyTorch's ROCm builds, but are untested.
- **It chooses, explains, and lets you override.** Give a recall target and siann calibrates how deep to search and
  picks the method and, for each batch size, the device, from timings on your data and machine; `index.plan` says
  what it chose, and every choice can be overridden ([What siann chooses for you](#what-siann-chooses-for-you)).
- **Few dependencies.** NumPy, plus MLX on Apple silicon or PyTorch for NVIDIA GPUs: no FAISS, no CUDA toolkit, no
  compiler, since the GPU kernels compile as siann runs. The CPU engine is Rust inside the wheels, its BLAS built
  in; the Rust crate needs only rayon and serde_json.

**Scope.** siann searches dense vectors in memory on one machine, up to tens of millions of vectors. It has no
compressed indexes and no filtering by metadata; for collections far larger than memory, or filtered search, FAISS
or a vector database fits better.

Start with the [quickstart notebook](https://github.com/vglazer/siann/blob/main/examples/quickstart.ipynb).

## From research to production

Research and serving usually live in different tools: an index built and tuned in a notebook is rebuilt, or
approximated, by whatever the service runs. With siann they share one index file and one engine, each step on the
hardware that suits it: GPUs build and take large batches, CPUs answer single queries and serve.

1. **Build on a GPU, or bring a graph.** siann builds a graph over a million vectors in 11-17 seconds on a Mac's
   GPU, and on NVIDIA GPUs too, calibrated to a recall target on your queries:
   `siann.Index(xb, "cosine", recall=0.95, kind="graph", calibration_queries=xq).save("docs.siann")`. On NVIDIA GPUs,
   [cuVS](https://github.com/rapidsai/cuvs) (NVIDIA's vector search library), if installed, can build the graph
   instead: an optional plug-in, which siann does not need ([PLUGINS](PLUGINS.md#cuvs)). A CAGRA graph cuVS already
   built and saved becomes a siann index without a rebuild, and without cuVS: `siann.Index.from_cagra(path,
   "cosine", recall=0.95)`; cuVS's default 64 links per vector are pruned to siann's 32, which searches within 4% of
   the original's speed ([PLUGINS](PLUGINS.md#graphs-built-elsewhere)).
2. **Study it in Python,** on a laptop or in a notebook: `index.plan` says what was chosen and why, every choice
   can be pinned and compared, exact search checks the neighbors, `index.calibrate(queries)` retargets it as real
   queries arrive, and `index.add()` grows it, new vectors linked into the graph without a rebuild.
3. **Tune it for the servers.** Loaded on a machine like them, the index times its CPU paths there, at every
   batch size, and `save` keeps those routes beside the calibration.
4. **Serve it from Rust.** The [siann crate](https://crates.io/crates/siann) loads the file on each server, with no
   Python, and answers each batch on the path measured fastest for its size. It is the engine the Python package
   itself runs on the CPU, so what was measured in research is what runs in production: the same neighbors and
   scores.

## What siann chooses for you

- **How hard to search.** A recall target is calibrated when the index is built: the fewest IVF lists to scan
  and the narrowest graph search that reach it on a sample of queries (`calibration_queries=`, or the index's
  own vectors). It holds on average for queries like the sample: on new queries recall lands within a few
  thousandths of the target either way (1,000 calibration queries carry about 0.006 of sampling noise), and
  calibrating on the index's own vectors falls 0.005-0.01 short when the queries differ from them: pass
  representative `calibration_queries=` and check recall where it matters. `search(..., nprobe=)` sets the IVF's
  depth for one search.
- **Which method, on which device, for each batch size.** Every path, exact search included, is timed at batch
  sizes from 1 to 4,096 when the index is built, and each search takes the fastest for its size: typically
  the graph on the CPU for single queries and small batches, the GPU for large ones.
- **A graph where it pays, by any metric.** siann's own graphs serve L1 and L-infinity as well (by L1 on SIFT1M,
  6.2 times siann's IVF at recall 0.95); a graph built on one machine is searched on another at the width
  calibrated for it, and a graph that cannot reach the target is declined.
- **As the index changes,** it merges added vectors, recalibrates, re-clusters, and switches methods once
  another is faster (a graph index extends its graph at each merge, in about 0.4 s per 10,000 added vectors, and
  rebuilds it when the index doubles); it can start empty, keep your own ids, and be searched from several
  threads while it changes.

GPU searches stay within a memory budget, and an index too large for the GPU stays on the CPU
([IMPLEMENTATION](IMPLEMENTATION.md) explains each choice).

## How it compares

[FAISS](https://github.com/facebookresearch/faiss) (Meta), the standard for similarity search, is the benchmark to
beat, on the CPU and on the GPU. Queries per second of siann divided by FAISS's on the same machine, above 1 where
siann is faster: exact search returning the same neighbors, approximate search at matched recall.
[BENCHMARKS](BENCHMARKS.md) has every measurement, siann's and FAISS's paths, and the scripts that reproduce them.

The Mac numbers are from a dedicated Apple M3 Max, the NVIDIA numbers from a Tesla T4 rented on Kaggle, and the
Linux numbers from shared machines, which are noisier.

**On a Mac** (an Apple M3 Max, FAISS 1.16):

| Search | 1 query | 100 queries | Large batches |
| --- | --- | --- | --- |
| Exact, L2 | 0.85x (CPU exact) | **2.28x** (GPU exact) | **5.36x** (GPU exact) |
| Exact, cosine | **1.01x** (CPU exact) | **2.36x** (GPU exact) | **5.05x** (GPU exact) |
| Exact, inner product | **1.78x** (GPU exact) | **4.56x** (GPU exact) | **3.60x** (GPU exact) |
| Exact, L1 | **1.83x** (CPU exact) | **14.2x** (GPU exact) | **17.9x** (GPU exact) |
| Exact, L-infinity | **8.87x** (CPU exact) | **29.8x** (GPU exact) | **38.6x** (GPU exact) |
| SIFT1M, recall 0.95 | **1.30x** (CPU graph) | 0.91x (CPU graph) | **5.77x** (GPU graph) |
| SIFT1M, recall 0.99 | **1.64x** (CPU graph) | **1.20x** (CPU graph) | **6.59x** (GPU graph) |
| Music-100, recall 0.95 | **1.29x** (CPU IVF) | **1.10x** (CPU graph) | **4.85x** (GPU graph) |
| Music-100, recall 0.99 | **3.59x** (CPU IVF) | **2.34x** (CPU graph) | **4.74x** (GPU IVF) |
| GloVe, recall 0.95 | **4.73x** (CPU IVF) | **3.61x** (GPU IVF) | **7.58x** (GPU IVF) |
| GloVe, recall 0.99 | **2.14x†** (CPU IVF) | **2.53x†** (GPU IVF) | **3.41x†** (GPU IVF) |
| DBpedia, recall 0.95 | 0.96x (CPU graph) | **1.63x** (GPU graph) | **2.00x** (GPU IVF) |
| DBpedia, recall 0.99 | **1.73x** (CPU graph) | **1.65x** (CPU graph) | **2.26x** (GPU IVF) |

In brackets, the device and method siann searched by. Large batches: 9,000 queries for approximate search, 10,000
for exact search. Exact search runs on SIFT (L2, L1), GloVe (cosine), Music-100 (inner product) and 200,000
Gaussian vectors (L-infinity). FAISS's side: for exact search its faster flat index (its CPU, or its GPU through
Metal in calls of at most 1,000 queries); for approximate search its HNSW (a graph index) on the CPU, its fastest
variant (byte vectors on SIFT, float16 on DBpedia), its GPU IVF being no faster at matched recall in any case
measured. † FAISS's HNSW reaches at most 0.959 on GloVe (efSearch 1,024), siann 0.989-0.990: there siann is faster
at higher recall.

**On an NVIDIA GPU** (a Tesla T4 on Kaggle, FAISS 1.14 on the GPU; 200,000 vectors of 128 dimensions):

| Search | 1 query | 100 queries | 1,000 queries |
| --- | --- | --- | --- |
| Exact, L1 and L-infinity | **1.26x** (GPU exact) | **1.13-1.15x** (GPU exact) | **1.44-1.47x** (GPU exact) |
| Exact, L2 | 0.93x (GPU exact) | 0.86x (GPU exact) | **1.12x** (GPU exact) |
| Exact, inner product and cosine | 0.88-0.91x (GPU exact) | 0.77-0.78x (GPU exact) | **1.04-1.07x** (GPU exact) |
| IVF, recall 0.95 / 0.99 | 0.50x / 0.47x (CPU IVF) | **1.81x** / **2.40x** (GPU IVF) | **2.73x** / **3.05x** (GPU IVF) |
| Graph, recall 0.95 / 0.99 | **1.53x** / **1.04x** (CPU graph) | **1.34x** / **1.99x** (GPU graph) | **2.17x** / **3.12x** (GPU graph) |

Exact search on Gaussian vectors against FAISS's GPU brute force; approximate search on SIFT's first 200,000
against FAISS's GPU IVF (`GpuIndexIVFFlat`) with as many lists, at the recall siann's target reached; in brackets,
siann's path (its CPU there: Kaggle's). FAISS's graph index on NVIDIA GPUs (`GpuIndexCagra`) runs cuVS's CAGRA
search, which siann was measured against directly on the same T4: siann's search is 2.4-3.7 times as fast for
single queries and 1.7-2.5 times in batches of 100, the two are within 10% at 1,000, and cuVS's is faster from
4,096 queries, where siann sends those batches to it if cuVS is installed ([PLUGINS](PLUGINS.md#cuvs)).

**On Linux CPUs** siann's lead is smaller, and FAISS leads in more cases. On GitHub's shared 4-CPU runners
(x86-64 and ARM; synthetic data, one pass each, which differ by up to about 30%), siann's exact search is 0.85-4.3
times FAISS's for L2 and inner product, 1.7-3.0 times for L1 and 14-34 times for L-infinity. In approximate search
there, siann's IVF is 3.1-4.1 times FAISS's IVF on single queries but 0.57-0.91 times from 10 queries, and FAISS's
HNSW is 1.2-2.9 times as fast as siann's IVF. With siann's graph, on SIFT1M and Music-100 in a 4-CPU Linux
container, siann is 0.78-1.78 times FAISS's HNSW. [BENCHMARKS](BENCHMARKS.md#on-linux) has the tables.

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
approx.save("approx.siann")                  # siann.Index.load("approx.siann"), on another machine too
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
loads the file `index.save` wrote and searches it on the CPU, each batch on the path the index routes its size to,
at the calibrated widths: the same engine the Python package runs on the CPU, so the same neighbors and scores.
Building stays in Python, on whatever hardware builds fastest.

```rust
// in Python: siann.Index(xb, "cosine", recall=0.95).save("approx.siann")
let index = siann::Index::load("approx.siann")?;
let queries = vec![0.1f32; 100 * index.dim()];                  // 100 queries, row by row
let found = index.search(&queries, 10)?;                         // each query's 10 nearest, best first
let exact = index.search_with(&queries, 10, siann::Method::Exact)?;
println!("{:?} {:?}", &found.ids[..10], &found.scores[..10]);
```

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
