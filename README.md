# siann

[![CI](https://github.com/vglazer/siann/actions/workflows/ci.yml/badge.svg)](https://github.com/vglazer/siann/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/siann)](https://pypi.org/project/siann/)
[![crates.io](https://img.shields.io/crates/v/siann?label=crates.io)](https://crates.io/crates/siann)
[![Documentation](https://img.shields.io/readthedocs/siann/latest)](https://siann.readthedocs.io)

![One query (an orange dot) among 600 points, and its 25 nearest by three metrics, found by siann: under L2 they fill a circle around the query, under L1 a diamond, under L-infinity a square](https://raw.githubusercontent.com/vglazer/siann/main/assets/metrics.png)

*One query's 25 nearest points by Euclidean (L2), Manhattan (L1) and Chebyshev (L-infinity) distance.*

**Fast nearest-neighbor search for dense vectors, on the CPU (Linux, macOS and Windows) and on Apple and NVIDIA
GPUs. siann calibrates to your data, chooses how to search, says why, and measures your machine when you ask; one
index file goes from the first experiment to a Rust service.**

- **Fast.** Against FAISS on the same hardware, CPU against CPU and GPU against GPU: on a Mac, exact search in
  batches 1.6-5.3 times as fast on either device (but for large inner-product batches on the CPU, 0.79 times), and
  approximate search on the CPU at the same recall 1.0-4.3 times FAISS's HNSW for single queries; on an NVIDIA T4,
  siann's IVF and graph 1.3-3.1 times FAISS's GPU IVF in batches. [How it compares](#how-it-compares) has every
  case, including those where FAISS is faster.
- **The same everywhere.** Exact search, an IVF and CAGRA graphs (a graph index designed for GPUs), by L2, cosine,
  inner product, L1 and L-infinity, each in siann's own code on every device: Rust on the CPU (Linux, macOS and
  Windows; x86-64 and ARM), Metal on Apple's GPU, Triton on NVIDIA's, and, experimentally, exact search on Google's
  TPUs in Pallas ([BACKENDS](BACKENDS.md#pytorch-tpu-experimental)). Every device finds the same neighbors, up to
  near-ties, and an index saved on one machine loads on another, in Python or in a Rust service. AMD GPUs should
  work through PyTorch's ROCm builds, but are untested.
- **A like-for-like benchmark across hardware.** One index, calibrated to one recall target and searched by the same
  algorithms on the CPU, Apple's GPU and NVIDIA's (and, for exact search, a TPU), each device checked to find the
  same neighbors: a difference in speed is the hardware's, not a different index or a different recall. A CAGRA
  graph cuVS built joins in without a rebuild, searched by siann on every device or by cuVS's own search on
  NVIDIA, on the same graph; `index.graph_stats` counts each search's work, to study a graph apart from any
  hardware.
- **A test-bed for research on CAGRA graphs, on any hardware.** Build a CAGRA graph once, on an NVIDIA GPU with
  cuVS or siann or on a Mac with siann, and study it anywhere, without the GPU: `siann.read_cagra(path)` reads
  cuVS's graph as cuVS built it, every link kept, on a Mac or any CPU and without cuVS, for your own analysis or
  search code; `siann.Index.from_cagra` makes a siann index of it, whose `index.graph_stats` counts each search's
  work; and siann's own graph of the same vectors is one build away, to compare with. Ideas for searching CAGRA
  graphs can be tried there before they reach a GPU ([PLUGINS](PLUGINS.md#graphs-built-elsewhere)).
- **It chooses, explains, and lets you override.** Give a recall target and siann calibrates how deep to search on
  your data. How each search runs (the method, the device, the CPU's settings) follows defaults chosen for a
  typical laptop, which need no tuning there; on a server or a cloud VM, whose sizes vary, `index.tune()`, the one
  way to measure your machine, times them there instead, and a saved index keeps what was measured and loads as it
  was saved. `index.plan` says what siann chose and why, and every choice can be
  overridden ([What siann chooses for you](#what-siann-chooses-for-you)).
- **Few dependencies.** NumPy, plus MLX on Apple silicon or PyTorch for NVIDIA GPUs (and TorchTPU with JAX for a
  TPU): no FAISS, no CUDA toolkit, no compiler, since the GPU kernels compile as siann runs. The CPU engine is Rust inside the wheels, its BLAS built
  in; the Rust crate needs only rayon and serde_json.

**Scope.** siann searches dense vectors in memory on one machine, up to tens of millions of vectors. It has no
compressed indexes and no filtering by metadata; for collections far larger than memory, or filtered search, FAISS
or a vector database fits better.

Start with the [quickstart notebook](https://github.com/vglazer/siann/blob/main/examples/quickstart.ipynb).

## From research to production

With siann, one index file and one engine go from the first experiment to the servers, each step on the hardware
that suits it: GPUs build and take large batches, CPUs answer single queries and serve.

1. **Build on a GPU, or bring a graph.** siann builds a graph over a million vectors in 11-17 seconds on a Mac's
   GPU, and on NVIDIA GPUs too, calibrated to a recall target on your queries:
   `siann.Index(xb, "cosine", recall=0.95, kind="graph", calibration_queries=xq).save("docs.siann")`. On NVIDIA GPUs,
   [cuVS](https://github.com/rapidsai/cuvs) (NVIDIA's vector search library), if installed, can build the graph
   instead: an optional plug-in, which siann does not need ([PLUGINS](PLUGINS.md#cuvs)). A CAGRA graph cuVS already
   built and saved becomes a siann index without a rebuild, and without cuVS: `siann.Index.from_cagra(path,
   "cosine", recall=0.95)`; cuVS's default 64 links per vector are pruned to siann's 32, which searches within 4% of
   the original's speed; `siann.read_cagra(path)` reads the graph as built instead, all 64 links, to study it
   ([PLUGINS](PLUGINS.md#graphs-built-elsewhere)).
2. **Study it in Python,** on a laptop or in a notebook: `index.plan` says what was chosen and why, every choice
   can be pinned and compared, exact search checks the neighbors, `index.calibrate(queries)` retargets it as real
   queries arrive, and `index.add()` grows it, new vectors linked into the graph without a rebuild.
3. **Tune it for the servers.** On a machine like them, `index.tune()` times the CPU's choices and paths there,
   at every batch size, and `save` keeps them beside the calibration; a saved index loads as it was saved.
4. **Serve it from Rust.** The [siann crate](https://crates.io/crates/siann) loads the file on each server, with no
   Python, and answers each batch on the path the file's routes give for its size. It is the engine the Python package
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
- **Which method, on which device, for each batch size.** By siann's defaults, without timing: the graph on the CPU
  for single queries and small batches, the GPU for large ones, the IVF where there is no graph; exact search on
  the GPU from a batch size set per metric. They are the same on every build and close to the fastest in most
  cases, but not all (Music-100's batches on 4 Linux CPUs: 0.65-0.95 of the fastest). `index.tune()`, or
  `tune=True` at the build, measures every path, exact search's device and the CPU's own settings on your machine
  ([TUNING](TUNING.md#how-to-tune)).
- **A graph where it pays, by any metric.** siann's own graphs serve L1 and L-infinity as well (by L1 on SIFT1M,
  6.2 times siann's IVF at recall 0.95); a graph built on one machine is searched on another at the width
  calibrated for it, and a graph that cannot reach the target is declined, unless asked to keep it.
- **As the index changes,** it merges added vectors, recalibrates, re-clusters, and switches methods once
  another is faster (a graph index extends its graph at each merge, in about 0.4 s per 10,000 added vectors, and
  rebuilds it when the index doubles); it can start empty, keep your own ids, and be searched from several
  threads while it changes.

GPU searches stay within a memory budget, and an index too large for the GPU stays on the CPU
([IMPLEMENTATION](IMPLEMENTATION.md) explains each choice).

## How it compares

[FAISS](https://github.com/facebookresearch/faiss) (Meta), the standard for similarity search, is the benchmark to
beat, on the CPU and on the GPU. Queries per second of siann divided by FAISS's on the same machine and device (CPU
against CPU, GPU against GPU), above 1 where siann is faster: exact search returning the same neighbors, approximate
search at matched recall. [BENCHMARKS](BENCHMARKS.md) has the measurements, each side's paths, and the scripts that
reproduce them.

The Mac numbers are from a dedicated Apple M3 Max, the NVIDIA numbers from a Tesla T4 rented on Kaggle, and the
Linux numbers from shared machines, which are noisier. The Mac's approximate search and the Linux CPUs are measured
with siann 3.2.0, tuned on each machine (`tune=True`), as it would be deployed, and the NVIDIA figures and the Mac's
exact search by L1 and L-infinity with siann 3.2.0; the Mac's other exact search with siann 2.3.0 ([BENCHMARKS](BENCHMARKS.md) gives each).

**On a Mac** (an Apple M3 Max, FAISS 1.16). Exact search, siann's CPU against FAISS's CPU and siann's GPU
against FAISS's GPU (its Metal path), by queries per search:

| Exact search | CPU: 1 query | 100 | 10,000 | GPU: 1 query | 100 | 10,000 |
| --- | --- | --- | --- | --- | --- | --- |
| L2 | **1.66x** | **4.03x** | **1.65x** | 0.66x | **2.27x** | **5.30x** |
| Cosine | **1.77x** | **3.40x** | **1.72x** | 0.74x | **2.41x** | **5.21x** |
| Inner product | **1.03x** | **3.24x** | 0.79x | **1.92x** | **4.29x** | **5.17x** |
| L1 | **2.04x** | **1.95x** | **2.36x** | FAISS: none | FAISS: none | FAISS: none |
| L-infinity | **11.38x** | **4.72x** | **5.24x** | FAISS: none | FAISS: none | FAISS: none |

Approximate search on the CPU, against FAISS's HNSW (a graph index) at the same recall; in brackets, siann's
fastest CPU path:

| Dataset | Recall target | 1 query | 100 queries | 9,000 queries |
| --- | --- | --- | --- | --- |
| SIFT1M | 0.95 | **1.38x** (graph) | **1.25x** (graph) | **1.30x** (graph) |
| | 0.99 | **1.59x** (graph) | **1.37x** (graph) | **1.46x** (graph) |
| Music-100 | 0.95 | **1.21x** (graph) | **1.25x** (graph) | **1.28x** (graph) |
| | 0.99 | **2.29x** (graph) | **1.99x** (graph) | **2.25x** (graph) |
| GloVe | 0.95 | **4.33x** (IVF) | **2.87x** (graph) | **3.19x** (graph) |
| | 0.99 | **2.16x†** (IVF) | 0.62x† (IVF) | 0.57x† (IVF) |
| DBpedia | 0.95 | 1.00x (graph) | **1.13x** (graph) | **1.13x** (graph) |
| | 0.99 | **1.71x** (graph) | **1.72x** (graph) | **1.73x** (graph) |

Exact search runs on SIFT (L2, L1), GloVe (cosine), Music-100 (inner product) and 200,000 Gaussian vectors
(L-infinity), against FAISS's flat index (on its GPU in calls of at most 1,000 queries); FAISS has no GPU path for
L1 and L-infinity. FAISS's HNSW is its fastest variant (byte vectors on SIFT, float16 on DBpedia). † FAISS's HNSW
reaches at most 0.959 on GloVe (efSearch 1,024), siann 0.989: there siann's figure is at higher recall.
Approximate search on the GPU, siann's against FAISS's GPU IVF (through Metal, as many lists as siann's IVF, at the
recall siann reached); in brackets, siann's fastest GPU path:

| Dataset | Recall target | 1 query | 100 queries | 9,000 queries |
| --- | --- | --- | --- | --- |
| SIFT1M | 0.95 | 0.70x (graph) | **3.99x** (graph) | **28.50x** (graph) |
| | 0.99 | 0.59x (graph) | **6.46x** (graph) | **35.85x** (graph) |
| Music-100 | 0.95 | 0.76x (IVF) | **2.42x** (IVF) | **7.86x** (graph) |
| | 0.99 | 0.44x (IVF) | **2.98x** (IVF) | **6.99x** (graph) |
| GloVe | 0.95 | 0.32x (IVF) | **3.87x** (IVF) | **8.09x** (IVF) |
| | 0.99 | 0.30x (IVF) | **5.79x** (IVF) | **7.77x** (IVF) |

siann routes single queries to its CPU, where a GPU call's fixed cost does not apply. DBpedia has no GPU row: FAISS's
GPU IVF, run in a process of its own, does not fit in the Mac's 64 GB beside the rest of the comparison.

**On an NVIDIA GPU** (a Tesla T4 on Kaggle, FAISS 1.14; 200,000 vectors of 128 dimensions), siann's GPU against
FAISS's GPU:

| Search | 1 query | 100 queries | 1,000 queries |
| --- | --- | --- | --- |
| Exact, L1 and L-infinity | **1.21-1.23x** | **1.10-1.14x** | **1.38-1.40x** |
| Exact, L2 | 0.89x | 0.78x | 0.98x |
| Exact, inner product and cosine | 0.88x | 0.70-0.72x | 0.91-0.93x |
| IVF, recall 0.95 / 0.99 | 0.26x / 0.28x | **1.65x** / **2.33x** | **2.70x** / **3.06x** |
| Graph, recall 0.95 / 0.99 | 0.28x / 0.22x | **1.33x** / **1.96x** | **2.17x** / **3.14x** |

Exact search on Gaussian vectors against FAISS's GPU brute force; approximate search on SIFT's first 200,000
against FAISS's GPU IVF (`GpuIndexIVFFlat`) with as many lists, at the recall siann's target reached. A single
query costs siann's GPU a call's fixed time, so siann routes single queries to its CPU; FAISS's CPU was not
measured there. FAISS's graph index on NVIDIA GPUs (`GpuIndexCagra`) runs cuVS's CAGRA search; on the same T4
siann's search is 2.2-3.3 times as fast for single queries and 1.7-2.4 times in batches of 100, and from 1,000
queries at recall 0.99 cuVS's is 4-6% faster: `graph_search="cuvs"` searches with it ([PLUGINS](PLUGINS.md)).

**On Linux CPUs** siann's lead is smaller, and FAISS leads in more cases. On GitHub's shared 4-CPU runners
(x86-64 and ARM; synthetic data, one pass each, which differ by up to about 30%), siann's exact search is 0.83-3.8
times FAISS's for L2 and inner product, 1.5-5.0 times for L1 and 14-36 times for L-infinity. In approximate search
there, siann's IVF is 6.2-6.3 times FAISS's IVF on single queries and 0.83-1.78 times from 10 queries, and FAISS's
HNSW is 1.04-2.5 times as fast as siann's IVF. With siann's graph, on SIFT1M and Music-100 in a 4-CPU Linux
container, siann is 0.95-1.49 times FAISS's HNSW (siann 2.3.1). [BENCHMARKS](BENCHMARKS.md#on-linux) has the tables.

## Install

```sh
uv add siann            # or: pip install siann
```

Python 3.12 or later. siann runs on the CPU on Linux, macOS and Windows, and on the GPU too on Macs with Apple
silicon, where it installs [MLX](https://github.com/ml-explore/mlx), Apple's array framework; with
[PyTorch](https://pytorch.org) installed, it also searches on an NVIDIA GPU (`backend="torch"`: exact search, the IVF
and graphs). Wheels (built packages) cover Linux on x86-64 and ARM, macOS on Apple silicon and Windows on x86-64;
the x86-64 ones need a processor with AVX2 (Intel from 2013, AMD from 2015), and
`pip install --no-binary siann siann` builds from source elsewhere, with a [Rust](https://rustup.rs) toolchain. On a
Google Cloud TPU VM, `pip install "siann[tpu]"` adds the experimental TPU backend, for exact search
([BACKENDS](BACKENDS.md#pytorch-tpu-experimental)).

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
one of `index.paths`), `backend="torch"` for PyTorch instead of MLX (on Apple's GPU or an NVIDIA one), and
`index.tune()` to measure your machine ([TUNING](TUNING.md)). The API is what `siann` exports, documented in the [API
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
| [BENCHMARKS](BENCHMARKS.md) | siann against FAISS: the measurements and the scripts that reproduce them |
| [BACKENDS](BACKENDS.md) | MLX and PyTorch, the frameworks `backend=` chooses for GPU work (on Apple's GPU and NVIDIA's): what each offers, and their pitfalls |
| [PLUGINS](PLUGINS.md) | Optional libraries siann can build and search its graphs with, and how their graphs travel |
| [DATASETS](DATASETS.md) | SIFT1M, GloVe-100, Music-100, DBpedia OpenAI and Gaussian vectors |
| [CHANGELOG](CHANGELOG.md) | What each release changed |
| [DEVELOPMENT](DEVELOPMENT.md) | Building, testing and releasing |
| [API reference](https://siann.readthedocs.io/en/latest/API/) | Every public class, method and function |

These pages are also at [siann.readthedocs.io](https://siann.readthedocs.io).

## License

MIT ([LICENSE](https://github.com/vglazer/siann/blob/main/LICENSE))
