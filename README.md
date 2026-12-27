# siann

[![CI](https://github.com/vglazer/siann/actions/workflows/ci.yml/badge.svg)](https://github.com/vglazer/siann/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/siann)](https://pypi.org/project/siann/)
[![crates.io](https://img.shields.io/crates/v/siann?label=crates.io)](https://crates.io/crates/siann)
[![Documentation](https://img.shields.io/readthedocs/siann/latest)](https://siann.readthedocs.io)

![One query (an orange dot) among 600 points, and its 25 nearest by three metrics, found by siann: under L2 they fill a circle around the query, under L1 a diamond, under L-infinity a square](https://raw.githubusercontent.com/vglazer/siann/main/assets/metrics.png)

*One query's 25 nearest points by Euclidean (L2), Manhattan (L1) and Chebyshev (L-infinity) distance.*

**Graph search, decoupled from its library and its hardware.** CAGRA graphs usually live in cuVS, on NVIDIA's GPUs,
and HNSW graphs in FAISS. siann builds CAGRA graphs, reads cuVS's CAGRA and FAISS's HNSW graphs, writes either back in
both libraries' formats, and searches them with one engine, through the framework you already use:
[PyTorch](https://pytorch.org), for Apple's and NVIDIA's GPUs alike (`backend="torch"`), or MLX on a Mac.

**Its own GPU kernels, Apple's and NVIDIA's alike:** [Metal](https://developer.apple.com/metal/) on Apple's GPUs and
[Triton](https://triton-lang.org) on NVIDIA's, given equal attention, beside Rust on the CPU, and
[Pallas](https://docs.jax.dev/en/latest/pallas/) on Google's TPUs (experimental: exact search alone; AMD's GPUs
through ROCm unverified; [PLATFORMS](PLATFORMS.md), [BACKENDS](BACKENDS.md)). L1 distance, for which most libraries
have no fast path, gains most: on an M3 Max's GPU, siann's exact L1 search runs 13-17 times as fast as FAISS's
fastest, its CPU.

That makes siann a place to study graph search apart from any one platform, and to use new research before the
flagship libraries do: its searches stop once their answer has settled, by published rules neither FAISS nor cuVS
has. For dense vectors in memory on one machine, up to tens of millions of them; for compressed indexes, filtering by
metadata or collections larger than memory, FAISS or a vector database fits better.

Start with the [quickstart notebook](https://github.com/vglazer/siann/blob/main/examples/quickstart.ipynb).

## CAGRA and HNSW, out of their libraries

- **Search the graphs you have:** an HNSW graph built with FAISS, served by siann, searches 1.9-5.4 times as fast as
  through FAISS at the same recall on an M3 Max's CPU; a CAGRA graph built with cuVS searches on a Mac or a CPU,
  where cuVS does not run ([PLUGINS](PLUGINS.md#graphs-built-elsewhere)).
- **Carry graphs between FAISS and cuVS:** either kind written as FAISS's `IndexHNSWCagra` or in cuVS's CAGRA format,
  so FAISS's HNSW graphs run on cuVS's GPU search and cuVS's graphs on FAISS's CPU search
  ([PLUGINS](PLUGINS.md#carrying-graphs-between-libraries)).
- **A Mac is a first-class platform:** siann builds and searches graphs on Apple's GPU, with its own Metal kernels,
  where FAISS runs on the CPU alone.
- **Compare graphs and search methods apart:** both kinds run on the same engine with the same search methods, so a
  difference in speed or recall is the graph's or the method's, not the library's.
- **The same answer on each device:** every metric (L2, cosine, inner product, L1, L-infinity) on each; exact search
  finds the same neighbors, approximate search the same recall ([BACKENDS](BACKENDS.md)).

## Research, across communities and graph kinds

Ways to stop a graph search early come from several research communities, each on its own kind of graph, rarely
compared. siann runs them side by side on both kinds: Adaptive Beam Search (Al-Jazzazi et al., from theory: stop once
the next candidate lies well beyond the nearest found) and Terminus (Lu, Cidon and Freedman, from systems: stop once
the nearest found, down to some rank, stop changing; Patience in Proximity, from information retrieval, is its
simplest case), developed on HNSW and Vamana graphs, here on CAGRA's too. Each is calibrated to the recall you ask
for and kept only where it pays: at the same recall on an M3 Max's CPU, Adaptive Beam Search searches GloVe-100
1.5 times as fast (1.6 times on FAISS's HNSW graph of it) and NYTimes-256 1.7 times; on easy data neither rule is
kept. `stop=` chooses a rule or fixes its settings ([IMPLEMENTATION](IMPLEMENTATION.md#graph-approximate-search),
[TUNING](TUNING.md)).

## How it compares

Performance is a focus, though not the goal: a platform for studying graph search has to be fast enough to use.
siann's speed against [FAISS](https://github.com/facebookresearch/faiss), each in its fastest configuration, at the
same neighbors (exact search) or the same recall (approximate):

| Search | siann against FAISS |
| --- | --- |
| Exact, CPU | **1.05-11x** on an M3 Max, every metric; L1 **1.5-5x** on Linux |
| Graph, CPU, recall 0.95 | **1.1-1.7x** on an M3 Max, against FAISS's HNSW built and stored at its fastest |
| Approximate, GPU batches | **2.4-36x** on an M3 Max, **1.3-3.1x** on an NVIDIA T4, against FAISS's GPU IVF |
| Exact L1, GPU | **13-17x** on an M3 Max (FAISS has no GPU there), **1.1-1.4x** on a T4 |

Neither FAISS nor cuVS runs on a TPU, where siann's exact search runs at 1.5-2.5 times PyTorch's own
([BACKENDS](BACKENDS.md#pytorch-tpu)). [BENCHMARKS](BENCHMARKS.md) has every case, including those where FAISS is
faster (single queries on a GPU, exact L2 on NVIDIA, FAISS's HNSW in its default build on Linux), and the scripts
that reproduce them.

## What siann chooses for you

- **How deep to search, and when to stop:** calibrated to your recall target on a sample of your queries
  (`calibration_queries=`), with a stopping rule where one pays (above).
- **Which method and device for each batch size:** by default the graph on the CPU for single queries and small
  batches, the GPU for large ones; `index.tune()` measures your machine instead ([TUNING](TUNING.md#how-to-tune)).
- **When to adapt as the index grows:** it recalibrates as vectors are added and switches methods once another is
  faster.

Every choice can be overridden; [IMPLEMENTATION](IMPLEMENTATION.md) explains each one.

## Install

```sh
uv add siann            # or: pip install siann
```

Python 3.12 or later. siann runs on the CPU, on Apple's GPU through [MLX](https://github.com/ml-explore/mlx)
(installed with it on Macs) and, with [PyTorch](https://pytorch.org) installed, on NVIDIA GPUs. Wheels cover macOS
(Apple silicon), Linux (x86-64 and ARM) and Windows (x86-64); [PLATFORMS](PLATFORMS.md) gives each platform's support,
the versions siann supports, and how to build it elsewhere. Nothing else is needed: no FAISS (siann reads its graph
files itself), no CUDA toolkit, no compiler, and no OpenMP: siann's threads are its own, so it shares a process with
PyTorch, FAISS or anything else that uses OpenMP without the runtime clashes those cause each other. The CPU engine
is Rust inside the wheels, its BLAS built in.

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
