# siann

[![CI](https://github.com/vglazer/siann/actions/workflows/ci.yml/badge.svg)](https://github.com/vglazer/siann/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/siann)](https://pypi.org/project/siann/)
[![crates.io](https://img.shields.io/crates/v/siann?label=crates.io)](https://crates.io/crates/siann)
[![Documentation](https://img.shields.io/readthedocs/siann/latest)](https://siann.readthedocs.io)

**Fast nearest-neighbor search on any CPU and on Apple and NVIDIA GPUs, with few dependencies.** Do your
research on a Mac, build graphs on an NVIDIA GPU, and serve them from a Rust service on any CPU: the same index,
the same neighbors.

- **Fast.** Against FAISS on the same hardware: exact search on a Mac's GPU 2.7-6.0 times as fast for L2 and
  cosine, 18-25 times for L1; on an NVIDIA T4, at the same recall, siann's IVF 1.4-3.1 times FAISS's GPU IVF and
  its graph search 1.3-3.0 times; on the CPU, single queries through the graph 1.32 times FAISS's HNSW on SIFT.
  Where another library is faster, [How it compares](#how-it-compares) says so.
- **Universal.** Exact search, an IVF and CAGRA graphs (the graph index of NVIDIA's cuVS), by L2, cosine, inner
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
- **Few dependencies.** NumPy, MLX and PyTorch, and nothing else: no FAISS, no CUDA toolkit or compiler, no BLAS
  library of its own. siann's GPU kernels are compiled as it runs, by MLX and PyTorch's MPS backend on Apple's
  GPU and by Triton (which comes with PyTorch's CUDA builds) on NVIDIA's; on the CPU it is Rust inside its
  wheels, with a BLAS for matrix multiplies (on a Mac Apple's Accelerate, part of macOS, called from the Rust
  code; elsewhere NumPy's). MLX installs with siann on Apple silicon; PyTorch is needed
  only for NVIDIA GPUs. cuVS and mlxvs are optional plug-ins, used where they are installed and measured
  faster. The Rust crate needs only rayon and serde_json.

Start with the [quickstart notebook](https://github.com/vglazer/siann/blob/main/examples/quickstart.ipynb).

![One query (an orange dot) among 600 points, and its 25 nearest by three metrics, found by siann: under L2 they fill a circle around the query, under L1 a diamond, under L-infinity a square](https://raw.githubusercontent.com/vglazer/siann/main/assets/metrics.png)

*One query's 25 nearest points by Euclidean (L2), Manhattan (L1) and Chebyshev (L-infinity) distance.*

## Install

```sh
uv add siann            # or: pip install siann
```

Python 3.12 or later. siann runs on the CPU on Linux, macOS and Windows, and on the GPU too on Macs with Apple
silicon, where it installs [MLX](https://github.com/ml-explore/mlx), Apple's array framework; with
[PyTorch](https://pytorch.org) installed, it also searches on an NVIDIA GPU (`gpu="torch"`: exact search, the IVF
and graphs). Wheels (built packages) cover Linux on x86-64 and ARM, macOS on Apple silicon and Windows on x86-64;
the x86-64 ones need a processor with AVX2 (Intel from 2013, AMD from 2015), and
`pip install --no-binary siann siann` builds from source elsewhere, with a [Rust](https://rustup.rs) toolchain.

**Import siann before NumPy.** On Linux and Windows, siann sets up NumPy's BLAS as it loads, which can make
some CPU searches twice as fast; it warns if NumPy came first ([TUNING](TUNING.md#numpys-blas-on-linux-and-windows)).

## Python

```python
import siann                 # before NumPy: on Linux and Windows it sets NumPy's BLAS up first
import numpy as np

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

Scores are each metric's natural value: the distance for L2 (not squared), L1 and L-infinity, the similarity
for cosine and inner product. Every choice can be overridden: `kind="exact"`, `"ivf"` or `"graph"`,
`device="cpu"` or `"gpu"`, `nprobe=` for one search, `gpu="torch"` for PyTorch instead of MLX (on Apple's GPU or an NVIDIA one), and a profile
from `siann.tune` ([TUNING](TUNING.md)).

## Rust

Serve a saved index from a Rust service with the [`siann`](https://crates.io/crates/siann) crate, which needs
Rust 1.85 or later. Add it with `cargo add siann`; its API is documented on [docs.rs](https://docs.rs/siann). It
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
- **Graphs on any machine, by any metric.** siann builds and searches its own graphs (CAGRA graphs, the kind
  NVIDIA's cuVS builds) on the CPU and the GPU, on Linux and Windows too, for L1 and L-infinity as well: by L1
  on SIFT1M, 6.2 times siann's IVF at recall 0.95. A graph built elsewhere (by cuVS, mlxvs or siann on a GPU)
  is searched at the width calibrated for it. A graph that cannot reach the target is declined.
- **As the index changes,** it merges added vectors, recalibrates, re-clusters, and switches methods once
  another is faster; it can start empty, keep your own ids, and be searched from several threads while it
  changes.

GPU searches stay within a memory budget, and an index too large for the GPU stays on the CPU
([IMPLEMENTATION](IMPLEMENTATION.md) explains each choice).

## Backends, plug-ins and FAISS

siann's own code runs on every device through its backends ([BACKENDS](BACKENDS.md)): Rust on the CPU, MLX or
PyTorch on Apple's GPU, PyTorch with Triton on NVIDIA GPUs, the same methods and the same results on each. Another
library's implementation is a plug-in: optional, used where it is installed and measured faster, or where chosen.

- **[FAISS](https://github.com/facebookresearch/faiss)** (Meta) is the standard for similarity search on the CPU,
  and the main baseline below. siann does not call it.
- **[cuVS](https://github.com/rapidsai/cuvs)** (NVIDIA), a plug-in, is GPU search on NVIDIA GPUs; CAGRA is its
  graph index, and siann's graphs are CAGRA graphs. siann does not need it: on NVIDIA GPUs it runs its own exact
  search, IVF and graph search, through PyTorch (`gpu="torch"`). With cuVS installed, cuVS builds the graphs and
  its search is calibrated and timed beside siann's, each batch size going to the faster; `graph_builder="cuvs"`
  or `graph_search="cuvs"` chooses it. siann reads and writes cuVS's CAGRA files.
- **[mlxvs](https://github.com/mikepapadim/mlxvs)**, a plug-in, brings cuVS's methods to the Mac, on MLX. siann
  does not need it: it builds and searches its graphs itself on every device. With mlxvs installed
  (`pip install siann[graph]`, Apple silicon), mlxvs builds the graphs, 2.4-3.3 times faster than siann's
  builder, and its GPU search is calibrated and timed beside siann's, each batch size going to the faster.
  `graph_builder=` and `graph_search=` (`"siann"` or `"mlxvs"`) choose either, even where it is slower.

## How it compares

Queries per second of siann divided by the other library's, above 1 where siann is faster: exact search returning
the same neighbors, approximate search at matched recall. Each row names the device and the method on both sides.
[BENCHMARKS](BENCHMARKS.md) has the measurements and the scripts that reproduce them. The datasets
([DATASETS](DATASETS.md)): SIFT1M (image descriptors, L2), GloVe-100 (word embeddings, cosine), Music-100 (inner
product), DBpedia OpenAI embeddings (1,536 dimensions, cosine).

### Against FAISS

FAISS is the library to beat on every platform: on the CPU everywhere, through Metal on Apple's GPU (L2 and inner
product), through CUDA on NVIDIA's.

**On a Mac** (an Apple M3 Max, FAISS 1.16). FAISS's approximate method there is its HNSW (a graph index) on the
CPU: its GPU IVF is no faster at matched recall in any case measured.

| Workload | siann | FAISS | siann / FAISS |
| --- | --- | --- | --- |
| Exact, L1, 1,000 queries (SIFT, GloVe) | GPU (MLX) | flat index, CPU | **18.5-25x** |
| Exact, L-infinity, 1,000 queries (200,000 Gaussian vectors) | GPU (MLX) | flat index, CPU | **49x** |
| Exact, L1 and L-infinity | CPU (Rust) | flat index, CPU | L1 **3.8-4.3x**, L-infinity **7.3x** |
| Exact, L2, cosine, inner product, batches of 100 | GPU | flat index, GPU | **2.7-2.9x** |
| Exact, L2 and cosine, batches of 10,000 | GPU | flat index, GPU | **5.6-6.0x** |
| Exact, inner product, batches of 10,000 | GPU | flat index, CPU (its faster) | **3.5x** |
| Exact, L2, cosine, inner product | CPU (BLAS) | flat index, CPU | L2 and cosine **1.7-3.6x**, inner product 0.9-2.7x |
| Approximate, single queries, SIFT | graph, CPU | HNSW on bytes | **1.32x** |
| Approximate, single queries, Music-100 | IVF, CPU (4 threads) | HNSW | 1.05x |
| Approximate, single queries, GloVe | IVF, CPU (4 threads) | compressed HNSW | **1.5-3.1x** |
| Approximate, batches of 100, SIFT and Music-100 | graph, CPU | HNSW | 0.98x, 0.93x |
| Approximate, batches of 100, GloVe | IVF, GPU (float16 lists) | compressed HNSW | **1.2-1.8x** |
| Approximate, batches of 9,000, SIFT and Music-100 | graph, GPU (mlxvs's search) | HNSW | **3.2x**, **2.9x** |
| Approximate, batches of 10,000, GloVe | IVF, GPU (float16 lists) | compressed HNSW | **5.0x** |
| Approximate, DBpedia (a million vectors), single queries | graph, GPU (mlxvs's search) | HNSW | 0.36x |
| Approximate, DBpedia, batches of 100 and 9,000 | graph, GPU (mlxvs's search) | HNSW | **3.9x**, **9.2x** |

**On 4 Linux CPUs** (a Docker machine on the M3 Max), siann's index and graph built there, against FAISS's HNSW
there:

| Dataset | siann | Single queries | Batches of 10 | Batches of 100 |
| --- | --- | --- | --- | --- |
| SIFT1M (HNSW on bytes) | graph | **1.16x** | 0.84x | 0.99x |
| Music-100 | graph (single queries), IVF (batches) | 0.78x | 0.94x | **1.78x** |

**On an NVIDIA GPU** (a Tesla T4, FAISS 1.14, both on the GPU), 200,000 vectors of 128 dimensions: Gaussian for
exact search, SIFT's first 200,000 for approximate search, against FAISS's GPU IVF (`GpuIndexIVFFlat`) with as
many lists, at the recall siann's target reached:

| Workload | siann | FAISS | Batches of 100 | Batches of 1,000 |
| --- | --- | --- | --- | --- |
| Exact, L1 and L-infinity | Triton | brute force | **1.12-1.14x** | **1.39-1.41x** |
| Exact, L2 | cuBLAS and Triton | brute force | 0.64x | **1.05x** |
| Exact, inner product and cosine | cuBLAS and Triton | brute force | 0.73-0.75x | 0.88-0.92x |
| Approximate, recall 0.95 | IVF (Triton) | IVF | **1.44x** | **2.79x** |
| Approximate, recall 0.99 | IVF (Triton) | IVF | **2.16x** | **3.11x** |
| Approximate, recall 0.95 | graph (Triton) | IVF | **1.29x** | **1.89x** |
| Approximate, recall 0.99 | graph (Triton) | IVF | **1.94x** | **2.95x** |

### On a Mac, against mlxvs

mlxvs 0.16.1 runs on Apple's GPU, as siann's GPU code does; an M3 Max, both on the GPU unless stated. Where mlxvs
is installed, siann builds its graphs with it and times its search beside its own
([Backends, plug-ins and FAISS](#backends-plug-ins-and-faiss)).

| Workload | Single queries | Batches of 100 | Batches of 1,000 | Batches of 10,000 |
| --- | --- | --- | --- | --- |
| Exact (SIFT L2, GloVe cosine, Music-100 inner product) | **2.6-5.7x** | **2.6-3.2x** | | **3.0-3.8x** |
| Exact, DBpedia (1,536 dimensions, 100,000 vectors) | | | 1.1-1.2x | |
| IVF against IVF-Flat, SIFT and GloVe | **1.2-3.9x** | **1.6-4.2x** | | **1.7-2.4x** |
| IVF against IVF-Flat, Music-100 | **1.5-2.2x** | **1.3-1.7x** | | **1.2-1.3x** |
| Graph search, the same graph and width, SIFT | | 0.85-1.10x | **1.61-2.05x** | **2.20-2.45x** |
| Graph search, the same graph and width, Music-100 | | 0.65-0.83x | **1.46-1.69x** | **2.11-2.27x** |
| Graph search, the same graph and width, GloVe | | 0.58-0.59x | **1.13-1.25x** | **1.34-1.43x** |
| Graph: siann's on the CPU against mlxvs's on the GPU, SIFT and Music-100 | **10-11x** | | | |

Graph builds: mlxvs's are 2.4-3.3 times faster than siann's, and the graphs are close (siann's needs a search 3-9%
wider for recall 0.95).

### On NVIDIA, against cuVS

cuVS 26.06 on a Tesla T4, SIFT's first 200,000 vectors, both searches on the GPU (siann's in Triton, cuVS's
`single_cta`), on the same graph, each calibrated to the target. Where cuVS is installed, siann builds its graphs
with it and times its search beside its own, routing the batch sizes where cuVS's is faster to it.

| Workload | Batches of 100 | Batches of 1,000 |
| --- | --- | --- |
| Graph search, recall 0.95 (cuVS's graph, siann's) | **2.38x**, **2.43x** | 1.04x, 0.99x |
| Graph search, recall 0.99 (cuVS's graph, siann's) | **1.59x**, **1.61x** | 0.83x, 0.78x |
| Exact search and the IVF | not measured | not measured |

Graph builds: cuVS's in 4.3 s (0.9 s once warm in the same process), siann's in 4.3-4.8 s; siann's graph reaches
each target at a narrower width (27 against 30, 63 against 71).

## Documentation

| Document | What it covers |
| --- | --- |
| [Quickstart notebook](https://github.com/vglazer/siann/blob/main/examples/quickstart.ipynb) | Every feature, hands-on |
| [IMPLEMENTATION](IMPLEMENTATION.md) | How siann chooses, the search methods, the kernels, where other libraries are faster |
| [TUNING](TUNING.md) | What siann measures, on what, and how to measure it on your own queries, data and hardware |
| [BENCHMARKS](BENCHMARKS.md) | Every measurement, with the scripts that reproduce them |
| [BACKENDS](BACKENDS.md) | MLX, PyTorch (on Apple's GPU and on NVIDIA's) and siann's Rust code, and FAISS as the baseline: what each offers, and their pitfalls |
| [DATASETS](DATASETS.md) | SIFT1M, GloVe-100, Music-100, DBpedia OpenAI and Gaussian vectors |
| [DEVELOPMENT](DEVELOPMENT.md) | Building, testing, releasing, the rules for changing the code, and the ideas that do not pay |
| [API reference](https://siann.readthedocs.io/en/latest/API/) | Every public class, method and function |

These pages are also at [siann.readthedocs.io](https://siann.readthedocs.io).

## License

MIT ([LICENSE](https://github.com/vglazer/siann/blob/main/LICENSE))
