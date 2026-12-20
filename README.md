# siann

[![CI](https://github.com/vglazer/siann/actions/workflows/ci.yml/badge.svg)](https://github.com/vglazer/siann/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/siann)](https://pypi.org/project/siann/)
[![crates.io](https://img.shields.io/crates/v/siann?label=crates.io)](https://crates.io/crates/siann)
[![Documentation](https://img.shields.io/readthedocs/siann/latest)](https://siann.readthedocs.io)

![One query (an orange dot) among 600 points, and its 25 nearest by three metrics, found by siann: under L2 they fill a circle around the query, under L1 a diamond, under L-infinity a square](https://raw.githubusercontent.com/vglazer/siann/main/assets/metrics.png)

*One query's 25 nearest points by Euclidean (L2), Manhattan (L1) and Chebyshev (L-infinity) distance.*

**Nearest-neighbor search, and a platform for studying graph search, on any hardware.** siann builds CAGRA graphs,
imports the HNSW graphs FAISS builds and the CAGRA graphs cuVS builds, and searches any of them with one engine whose
searches stop once their answer has settled, which neither FAISS nor cuVS can do. It runs on CPUs, Apple and NVIDIA
GPUs, and Google's TPUs (exact search), and one index file goes from the first experiment to a Rust service.

**Scope.** siann searches dense vectors in memory on one machine, up to tens of millions of vectors. It has no
compressed indexes and no filtering by metadata; for collections far larger than memory, or filtered search, FAISS
or a vector database fits better.

Start with the [quickstart notebook](https://github.com/vglazer/siann/blob/main/examples/quickstart.ipynb).

## From research to production

One index file and one engine go from the first experiment to the servers:

1. **Build** it on a GPU (a graph over a million vectors in 11-17 seconds on a Mac's GPU), or import one: a CAGRA
   graph NVIDIA's [cuVS](https://github.com/rapidsai/cuvs) built (`Index.from_cagra`), or an HNSW graph FAISS built
   (`Index.from_hnsw`), searched as HNSW searches it, with the same results as FAISS's own search at the same width
   ([PLUGINS](PLUGINS.md)).
2. **Study** it in Python: `index.plan` explains each choice, `index.graph_stats` counts each search's work on
   any graph, `index.calibrate(queries)` retargets the index as real queries arrive, `index.add()` grows it without
   a rebuild. An index can start empty, keep your own ids, and be searched from several threads while it grows.
3. **Tune** it on a machine like the servers with `index.tune()`; `save` keeps the result.
4. **Serve** it from the [Rust crate](https://crates.io/crates/siann), without Python: the same engine, so the same
   neighbors.

## What siann chooses for you

- **How deep to search:** calibrated to your recall target on a sample of your queries.
- **When a graph search stops:** at the calibrated width, or earlier by one of two published rules, Adaptive Beam
  Search (once the next candidate lies well beyond the nearest found) or Patience in Proximity (once the nearest
  found stop changing), kept where it pays ([IMPLEMENTATION](IMPLEMENTATION.md#graph-approximate-search)). On
  GloVe-100 Adaptive Beam Search computes 36% fewer distances and searches 1.5 times as fast; on easy data neither
  is kept. `stop=` chooses a rule or fixes its settings ([TUNING](TUNING.md)).
- **Which method and device for each batch size:** by default the graph on the CPU for single queries and small
  batches, the GPU for large ones; `index.tune()` measures your machine instead ([TUNING](TUNING.md#how-to-tune)).
- **When to adapt as the index grows:** it recalibrates as vectors are added and switches methods once another is
  faster.

Every choice can be overridden; [IMPLEMENTATION](IMPLEMENTATION.md) explains each one.

## Flexible, and still fast

Every search runs on siann's own kernels: Rust on the CPU, [Metal](https://developer.apple.com/metal/) on Apple's
GPU, [Triton](https://triton-lang.org) on NVIDIA's, and [Pallas](https://docs.jax.dev/en/latest/pallas/) on Google's
TPUs (exact search). The Metal kernels, written once, compile in MLX or in PyTorch's MPS backend and run at the same
speed in both, and `backend="torch"` reaches all three accelerators with siann's kernels ([BACKENDS](BACKENDS.md)).
Exact search, an IVF and graphs, by L2, cosine, inner product, L1 and L-infinity, find the same neighbors on every
device, up to near-ties. The kernels are where the speed comes from: with only the frameworks' built-in operations,
every GPU backend ran slower than FAISS on a CPU.

None of this flexibility costs speed. Against [FAISS](https://github.com/facebookresearch/faiss) (Meta), the
standard for similarity search, each figure is siann's queries per second divided by FAISS's, above 1 where siann is
faster: exact search returning the same neighbors, approximate search at the same recall. L1 and L-infinity, which
most libraries treat as an afterthought, run up to 36 times as fast.

| Hardware | Search | siann against FAISS |
| --- | --- | --- |
| Apple M3 Max, CPU | Exact, every metric | **1.05-11.4x**, faster in every case |
| Apple M3 Max, CPU | Approximate, against FAISS's HNSW, recall 0.95 | **1.0-4.3x** |
| Apple M3 Max, GPU | Approximate, batches, against FAISS's GPU IVF (it has no GPU graph search) | **2.4-36x** |
| Apple M3 Max, GPU | Exact, L1 and L-infinity, batches, against FAISS's CPU (it has no GPU path for them) | **13-17x** and **30-36x** |
| Linux CPUs (4) | Graph, against FAISS's HNSW | 0.95-1.49x |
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

Python 3.12 or later. siann runs on the CPU on Linux, macOS and Windows, and on Apple's GPU through
[MLX](https://github.com/ml-explore/mlx), installed with it on Macs; with [PyTorch](https://pytorch.org) installed,
it also searches on NVIDIA GPUs. Wheels cover Linux (x86-64 and ARM), macOS (Apple silicon) and Windows (x86-64);
the x86-64 ones need AVX2 (Intel from 2013, AMD from 2015), and `pip install --no-binary siann siann` builds from
source elsewhere, with a [Rust](https://rustup.rs) toolchain. On a Google Cloud TPU VM, `pip install "siann[tpu]"`
adds the TPU backend ([BACKENDS](BACKENDS.md#pytorch-tpu)). Nothing else is needed: no FAISS (except to read its
graphs), no CUDA toolkit, no compiler; the CPU engine is Rust inside the wheels, its BLAS built in.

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

graph = siann.Index(xb, "cosine", recall=0.95, kind="graph", stop="auto")   # stops early where that pays
hnsw = siann.Index.from_hnsw("hnsw.faiss", "cosine", recall=0.95)           # an HNSW graph FAISS built
```

Scores are each metric's natural value: the distance for L2 (not squared), L1 and L-infinity, the similarity for
cosine and inner product. Every choice can be overridden: `kind="exact"`, `"ivf"` or `"graph"`, `device="cpu"` or
`"gpu"`, for one search `nprobe=` (the IVF's depth), `ef=` (the graph's width), `stop=` (its early termination) or
`path=` (the device and method, one of `index.paths`), `backend="torch"` for PyTorch instead of MLX (on Apple's GPU
or an NVIDIA one), and `index.tune()` to measure your machine ([TUNING](TUNING.md)). The API is what `siann`
exports, documented in the [API reference](https://siann.readthedocs.io); its modules are internal.

## Rust

Serve a saved index from a Rust service with the [`siann`](https://crates.io/crates/siann) crate, which needs
Rust 1.88 or later and depends only on rayon and serde_json. Add it with `cargo add siann`; its API is documented on [docs.rs](https://docs.rs/siann). It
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
| [PLUGINS](PLUGINS.md) | Optional libraries siann can build and search its graphs with, graphs cuVS and FAISS built, and how they travel |
| [DATASETS](DATASETS.md) | SIFT1M, GloVe-100, Music-100, DBpedia OpenAI, NYTimes-256, GIST-960 and Gaussian vectors |
| [CHANGELOG](CHANGELOG.md) | What each release changed |
| [DEVELOPMENT](DEVELOPMENT.md) | Building, testing and releasing |
| [API reference](https://siann.readthedocs.io/en/latest/API/) | Every public class, method and function |

These pages are also at [siann.readthedocs.io](https://siann.readthedocs.io).

## License

MIT ([LICENSE](https://github.com/vglazer/siann/blob/main/LICENSE))
