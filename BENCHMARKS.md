# Benchmarks

*Part of the [siann documentation](README.md#documentation).*

For each kind of similarity search on a Mac, which path is fastest, and by how much? Every comparison
is against the strongest option for the case in [FAISS](https://github.com/facebookresearch/faiss) (Meta's similarity-search library), its
compressed indexes included, with exact search
returning exactly FAISS's neighbors and approximate search compared at matched recall. Each section
names the scripts that reproduce it; they are in [benchmarks/](benchmarks/), and their raw output is in
[benchmarks/results/](benchmarks/results/). The [README](README.md#how-it-compares) sums up the
comparison, and [IMPLEMENTATION](IMPLEMENTATION.md) explains where the speed comes from.

## Setup

- **Machine:** Apple M3 Max (12 performance and 4 efficiency cores, 64 GB, 400 GB/s), 16 CPU threads.
- **Software:** FAISS 1.16 (CPU), MLX 0.32.4, PyTorch 2.15.0, NumPy with Apple's Accelerate.
- **Data:** SIFT1M, GloVe-100 (normalized, so that L2 ranks as cosine; `glove-raw` unnormalized, for
  inner product) and Gaussian vectors ([DATASETS](DATASETS.md)). k = 10 throughout.
- **Correctness:** every kernel and index is checked against NumPy's exact search (`check_kernels.py`,
  and `ivf_gpu.py --check` for MLX's IVF). Exact search agrees with FAISS's flat index in every
  configuration.
- **Recall** at 10 counts a returned neighbor as correct when it is no farther than the exact 10th
  nearest, so that ties broken differently (common on SIFT's integer data) are not misses
  (`agreement` in `backends.py`).
- **Timing:** batches are the median of three runs after a warm-up on the full query set; single-query
  throughput is one pass of 1,000 calls; latency is the median of 1,000 single calls after a warm-up.
  Repeated runs of the same configuration differ by up to 15%, so smaller differences are noise.
- **FAISS at its best:** its flat L2 needs `faiss.cvar.distance_compute_blas_threshold = 20`, and its
  compressed indexes need dimensions in multiples of 8; every comparison sets both ("FAISS at its best" has the
  rest). FAISS's Metal GPU path has a section of its own, its exact
  search run in calls of at most 1,000 queries ("FAISS's Metal path on the GPU").
- **FAISS is the baseline,** on the CPU and the GPU, on the Mac and on NVIDIA GPUs. siann's optional plug-ins
  (mlxvs on the Mac, cuVS on NVIDIA GPUs) appear only as siann with and without them ("mlxvs as a plug-in on
  the Mac", "cuVS as a plug-in on NVIDIA GPUs").

**Where each was measured:**

| Platform | Tested | Measured on | What it can and cannot show |
| --- | --- | --- | --- |
| macOS, Apple silicon | on every commit (CI), and on the M3 Max | a dedicated Apple M3 Max (16 CPU cores, 40-core GPU, 64 GB), quiet during each run | every Mac number; one machine, so other Apple chips are not measured |
| NVIDIA GPUs | through Triton's interpreter on every commit; on a T4 in the Kaggle runs | a Tesla T4 rented on Kaggle or Colab, in runs of about 5 minutes | the NVIDIA numbers; one older, smaller GPU, small collections (200,000 vectors) |
| Linux | on every commit (x86-64 and ARM) | GitHub's shared 4-CPU runners (an AMD EPYC 7763 and an ARM processor), and a Docker container on the M3 Max (4 CPUs) | that siann works and how it compares on a small machine; noisy (passes differ by up to about 30%), and nothing about scaling to a large server |
| Windows | on every commit (tests, wheels) | not benchmarked | |
| AMD GPUs | not tested | not measured | should work through PyTorch's ROCm builds and Triton's AMD backend |

## FAISS at its best

Meta's similarity-search library ([facebookresearch/faiss](https://github.com/facebookresearch/faiss)), the
benchmark siann is measured against. On the CPU the comparisons use its flat index for exact search, IVF-Flat and
IVF with scalar quantization, and HNSW (a graph index, its strongest CPU method for approximate search), plain and
compressed.

- **Its exact L2 is BLAS plus a top-k,** with Accelerate on a Mac, the same BLAS NumPy calls; siann's own
  BLAS path is faster mainly by choosing the tile sizes for the cache
  ([Exact search on the CPU](#exact-search-on-the-cpu)).
- **Set `faiss.cvar.distance_compute_blas_threshold = 20`** for exact L2 below 128 dimensions.
  FAISS 1.16 defaults it to 128,000, so with fewer queries it skips BLAS and runs 4-7 times slower
  (GloVe-100: 2.90 s against 0.42 s).
- **Keep its Metal GPU path's exact-search calls small.** FAISS 1.16's Mac builds include a Metal
  backend (flat and IVF indexes), whose GPU memory is counted outside the process: a call of 10,000
  queries against a million vectors needs more than 40 GB and can freeze the machine
  ([BENCHMARKS](#faisss-metal-path-on-the-gpu)). Its IVF index on the GPU is an opaque
  `faiss.Index`: set nprobe with `SearchParametersIVF`.
- **HNSW handles L1 well,** and is the method to beat for single queries and small batches.
- **Pad to a multiple of 8 dimensions for its compressed indexes.** Its scalar quantizer
  (`IndexIVFScalarQuantizer`, `IndexHNSWSQ`) has a fast SIMD path only for such dimensions: at 100
  (GloVe), float16 search is 6.5 times slower than at 104, and slower than float32. Zero columns leave
  L2 distances unchanged.
- **Its compressed indexes are strong.** `QT_8bit_direct` (bytes) and `QT_fp16` lists, not by residual,
  hold exactly the vectors siann's compressed lists do, and compression speeds up its HNSW 1.6-2.3
  times on SIFT. For bytes, FAISS also **rounds the query to integers** and computes in integer
  arithmetic: exact for integer queries like SIFT's, approximate for others.
- **Its IVF can split one query over threads** (`parallel_mode = 1`), but it pays about 100
  microseconds to wake the threads, as any split on a shared pool does.
- **Its inner product (`IndexFlatIP`) is faster than its L2** (0.29 against 0.46 s for 1,000 queries
  on GloVe), having no norms to add.
- **Its L-infinity (`METRIC_Linf`) is slow:** three times its own L1 time for exact search (0.97
  against 0.33 s on 200,000 Gaussian vectors).

## How it compares

The README's tables, summing up the sections below: queries per second of siann divided by FAISS's on the same
machine, above 1 where siann is faster; exact search returning the same neighbors, approximate search at matched
recall.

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
measured ("FAISS's Metal path on the GPU"). † FAISS's HNSW reaches at most 0.959 on GloVe (efSearch 1,024), siann
0.989-0.990: there siann is faster at higher recall.
Every path, siann's and FAISS's, at each batch size: [Against FAISS on a Mac, by path](#against-faiss-on-a-mac-by-path).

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
siann's path (its CPU there: Kaggle's).

What decides it:

- **Batch size:** the GPU pays a fixed cost per call; a graph index on the CPU touches far fewer vectors per
  query and wins small batches on SIFT-like data.
- **The data:** HNSW touches 7-9 times fewer vectors than an IVF on SIFT, 4-5 times on GloVe, where its
  scattered reads cost it the difference (`dist_counts.py`).
- **Recall:** HNSW's work grows faster with recall than an IVF's, so on SIFT the GPU IVF overtakes it in
  batches of 100 at recall 0.99.
- **The metric,** for exact search: L1 and L-infinity have no matrix-multiply form, so FAISS computes them
  with plain loops.
- **Not the framework:** a custom kernel runs at the same speed in MLX and PyTorch, and built-in operations
  lose to FAISS's CPU everywhere ("Framework built-in operations").

## Against FAISS on a Mac, by path

*Reproduce with `mac_faiss.py --dataset sift|music100|glove|dbpedia`.*

`siann.Index(xb, metric, recall=target, kind="graph", graph_builder="siann", graph_search="siann",
calibration_queries=...)` on an M3 Max (`kind="ivf"` where the graph's widest search falls short of the target:
GloVe at 0.99), calibrated on 1,000 of the dataset's queries and tested on the other 9,000, each path pinned
(`search(path=...)`), each query searched once (timing a few queries repeatedly keeps their rows in the caches and
flatters HNSW about twice as much as siann: `single_query_gap.py`); against FAISS 1.16's HNSW (M = 32, float32 and
its compressed storage: bytes on SIFT, float16 elsewhere) at the smallest efSearch up to 1,024 whose recall reaches
the lowest siann's paths reached (`mac_faiss_*.txt`). Queries per second of the fastest path on each side, its
recall, and the ratio:


**SIFT1M (L2):**

| Target | Batch | siann's fastest path | siann | FAISS HNSW | siann / FAISS |
| --- | --- | --- | ---: | ---: | ---: |
| 0.95 | 1 | graph, CPU | 20,173 (0.959) | 15,470 (bytes, ef 41, 0.955) | 1.30x |
| 0.95 | 100 | graph, CPU | 139,871 (0.959) | 152,922 (bytes, ef 41, 0.955) | 0.91x |
| 0.95 | 9,000 | graph, GPU | 1,334,355 (0.959) | 231,425 (bytes, ef 41, 0.955) | 5.77x |
| 0.99 | 1 | graph, CPU | 10,663 (0.992) | 6,521 (bytes, ef 110, 0.991) | 1.64x |
| 0.99 | 100 | graph, CPU | 86,939 (0.992) | 72,597 (bytes, ef 110, 0.991) | 1.20x |
| 0.99 | 9,000 | graph, GPU | 619,865 (0.992) | 94,070 (bytes, ef 110, 0.991) | 6.59x |

**Music-100 (inner product):**

| Target | Batch | siann's fastest path | siann | FAISS HNSW | siann / FAISS |
| --- | --- | --- | ---: | ---: | ---: |
| 0.95 | 1 | IVF, CPU, split over 4 threads | 19,700 (0.947) | 15,315 (float32, ef 52, 0.947) | 1.29x |
| 0.95 | 100 | graph, CPU | 147,661 (0.955) | 133,684 (float32, ef 52, 0.947) | 1.10x |
| 0.95 | 9,000 | graph, GPU | 1,008,154 (0.954) | 207,879 (float32, ef 52, 0.947) | 4.85x |
| 0.99 | 1 | IVF, CPU, split over 4 threads | 7,116 (0.992) | 1,983 (float32, ef 447, 0.991) | 3.59x |
| 0.99 | 100 | graph, CPU | 49,043 (0.992) | 20,944 (float32, ef 447, 0.991) | 2.34x |
| 0.99 | 9,000 | IVF, GPU, list-major | 115,981 (0.991) | 24,455 (float32, ef 447, 0.991) | 4.74x |

**GloVe (cosine):**

| Target | Batch | siann's fastest path | siann | FAISS HNSW | siann / FAISS |
| --- | --- | --- | ---: | ---: | ---: |
| 0.95 | 1 | IVF, CPU, split over 4 threads | 2,561 (0.947) | 541 (float32, ef 753, 0.947) | 4.73x |
| 0.95 | 100 | IVF, GPU, list-major | 21,381 (0.947) | 5,920 (float32, ef 753, 0.947) | 3.61x |
| 0.95 | 9,000 | IVF, GPU, list-major | 48,408 (0.947) | 6,388 (float32, ef 753, 0.947) | 7.58x |
| 0.99 | 1 | IVF, CPU, split over 4 threads | 810 (0.990) | 378 (float32, ef 1024, 0.959) | 2.14x |
| 0.99 | 100 | IVF, GPU, list-major | 10,399 (0.989) | 4,111 (float32, ef 1024, 0.959) | 2.53x |
| 0.99 | 9,000 | IVF, GPU, list-major | 15,025 (0.989) | 4,410 (float32, ef 1024, 0.959) | 3.41x |

**DBpedia (cosine, 1,536 dimensions):**

| Target | Batch | siann's fastest path | siann | FAISS HNSW | siann / FAISS |
| --- | --- | --- | ---: | ---: | ---: |
| 0.95 | 1 | graph, CPU | 2,887 (0.952) | 3,021 (float16, ef 62, 0.948) | 0.96x |
| 0.95 | 100 | graph, GPU | 17,737 (0.951) | 10,881 (float16, ef 62, 0.948) | 1.63x |
| 0.95 | 9,000 | IVF, GPU, list-major | 22,580 (0.948) | 11,315 (float16, ef 62, 0.948) | 2.00x |
| 0.99 | 1 | graph, CPU | 679 (0.989) | 393 (float16, ef 692, 0.989) | 1.73x |
| 0.99 | 100 | graph, CPU | 2,717 (0.989) | 1,645 (float16, ef 692, 0.989) | 1.65x |
| 0.99 | 9,000 | IVF, GPU, list-major | 3,785 (0.989) | 1,673 (float16, ef 692, 0.989) | 2.26x |

- **Single queries and small batches belong to the CPU,** through the graph, or the IVF split over 4 threads
  where its lists are few (Music-100, GloVe); large batches to the GPU, through the graph or the IVF's list-major
  scan; siann's recall is at or above FAISS's in every row.
- **FAISS leads in two cells:** SIFT's batches of 100 at recall 0.95 (0.91x), where its byte-vector HNSW is
  fastest, and DBpedia's single queries at 0.95 (0.96x), against its float16 HNSW (siann's CPU graph reads float16
  rows too from 256 dimensions).
- **GloVe at 0.99:** FAISS's HNSW reaches at most 0.959 at efSearch 1,024; siann's IVF 0.989-0.990.
- **DBpedia at 0.99:** siann's GPU graph search, held to width 512 at 1,536 dimensions by threadgroup memory,
  falls short and is left out; the CPU graph and the GPU IVF serve.

## Exact search against FAISS on a Mac, by path

*Reproduce with `mac_exact.py --case sift|glove|music100|sift-l1|gaussian-linf` (FAISS's GPU in a process of its own:
`--sides faiss-gpu`).*

`siann.Index(xb, metric)` on an M3 Max, each path pinned (`search(path="cpu-exact")`, `path="gpu-exact"`), against
FAISS 1.16's flat index on the CPU and, for L2 and inner product, on the GPU through Metal (calls of at most 1,000
queries; its batch of 10,000 timed on 3,000 queries, its GPU memory being held until the process ends). Each query
searched once, after a warm-up on others; siann's neighbors match FAISS's in every case (ties counted as found).
Queries per second, each side's fastest in bold, and the ratio of the two (`mac_exact_*.txt`, `mac_exact_*.json`):

| Case | Batch | siann CPU | siann GPU | FAISS CPU | FAISS GPU | Ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SIFT1M, L2 | 1 | **192** | 152 | 116 | **227** | 0.85x |
|  | 100 | 3,323 | **8,932** | 685 | **3,916** | 2.28x |
|  | 10,000 | 4,579 | **22,259** | 2,913 | **4,150** | 5.36x |
| GloVe, cosine | 1 | **214** | 158 | 116 | **212** | 1.01x |
|  | 100 | 2,682 | **8,385** | 701 | **3,550** | 2.36x |
|  | 10,000 | 4,208 | **18,890** | 2,518 | **3,743** | 5.05x |
| Music-100, inner product | 1 | 275 | **482** | **271** | 248 | 1.78x |
|  | 100 | 3,159 | **17,893** | 1,136 | **3,924** | 4.56x |
|  | 10,000 | 4,949 | **23,547** | **6,538** | 4,439 | 3.60x |
| SIFT1M, L1 | 1 | **214** | 194 | **117** |  | 1.83x |
|  | 100 | 1,751 | **9,024** | **634** |  | 14.2x |
|  | 10,000 | 2,069 | **11,592** | **646** |  | 17.9x |
| 200,000 Gaussian, L-infinity | 1 | **928** | 691 | **105** |  | 8.87x |
|  | 100 | 5,969 | **32,578** | **1,095** |  | 29.8x |
|  | 10,000 | 6,902 | **44,092** | **1,142** |  | 38.6x |

- **Single queries belong to the CPU** for L2, cosine, L1 and L-infinity, to the GPU for inner product; batches to
  the GPU throughout.
- **FAISS leads on single L2 queries** (0.85x) through its GPU, and the two are level on cosine (1.01x): both
  sides' single queries are a matrix-vector product over a million rows, bound by memory.
- **L1 and L-infinity** have no fast path in FAISS (no BLAS form, and no Metal kernel): siann's own kernels lead
  1.8-39 times.

## Exact search on the GPU

*Reproduce with `backends.py --dataset sift|glove`, `backends.py --metrics l1,linf`,
`backends.py --dataset glove-raw --metrics ip`, `profile_l2.py`.*

1,000 queries; the speed-up over FAISS's flat index on the CPU:

| Backend | SIFT L2 | SIFT L1 | GloVe L2 (cosine) | GloVe L1 |
| --- | ---: | ---: | ---: | ---: |
| FAISS flat (CPU), time | 0.405 s | 2.07 s | 0.431 s | 1.65 s |
| siann, MLX | 8.7x | 25x | 8.2x | 18.5x |
| siann, PyTorch MPS | 4.0x | 25x | 3.9x | 18.4x |
| siann, CPU (Rust for L1; BLAS for L2) | 1.7x | 4.3x | 1.9x | 3.9x |
| Best framework built-in operations (GPU) | 0.65x | 0.48x | 0.54x | 0.43x |
| Best framework built-in operations (CPU) | 0.35x | 0.57x | | |

- **Gaussian vectors** (1,000,000 of 128 dimensions, 1,000 queries): FAISS L2 0.39 s and L1 1.82 s;
  MLX 0.046 s (8.4x) and 0.082 s (22x); with 10,000 queries, 7.6x and 21x.
- **L-infinity** (200,000 Gaussian vectors; `linf_gaussian.txt`): FAISS 0.972 s, three times its own
  L1 (0.334 s); MLX 49.0x and PyTorch 47.2x, where for L1 they are 17.4x and 16.6x. siann's tiled
  kernel takes the same time for both metrics (0.019-0.021 s).
- **Inner product** (raw GloVe; `ip_exact_glove_raw*.txt`): MLX 17.7x FAISS's `IndexFlatIP` on 100
  queries (0.008 against 0.136 s), 5.9x on 1,000 (0.049 against 0.287 s), 4.1x on 10,000 (0.482 against
  1.985 s).
- **Small collections:** at 200,000 vectors the GPU barely pays for L2 (FAISS 0.079 s against MLX
  0.099 s, without `addmm`) and still does for L1 (0.300 against 0.106 s).
- **PyTorch's L2 gap is its matrix multiply:** 256 x 1M x 128 takes 6.7 ms in MLX and 14.2 ms in
  PyTorch (with `addmm`, 6.9 and 18.1 ms). The custom kernels run at the same speed in both (L1 0.082
  s; the top-k kernel 4.2 against 3.8 ms per tile).

## Exact search on the CPU

*Reproduce with `backends.py --backends faiss-cpu,siann-rust-cpu`, `blas_l2.py`, `rust_cpu_sweep.py`,
`cpu_small_batch.py`.*

**L1 and L-infinity: siann's Rust kernel.**

| | SIFT L1 | GloVe L1 | Gaussian L1 (1M) | Gaussian L-infinity (200,000) |
| --- | ---: | ---: | ---: | ---: |
| FAISS flat | 2.07 s | 1.65 s | 1.79 s | 0.972 s |
| siann Rust | 4.3x | 3.9x | 3.8x (0.471 s) | 7.3x (0.133 s) |

FAISS's L1 does about 70 G absolute differences per second, siann's about 270 G. Queries per thread task
(8 to 64) make no measurable difference; building the blocked layout takes 0.10-0.13 s for 1M x 128.

**Small batches** divide the base among threads below 512 queries
([IMPLEMENTATION](IMPLEMENTATION.md#on-the-cpu)). SIFT1M, queries per second, one thread per 32 queries
against divided, alternating in one process (`cpu_small_batch_ab.txt`; outputs identical,
`cpu_small_batch_after.txt`):

| Queries | 1 | 8 | 32 | 128 | 256 | 512 | 1,024 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| L1 | 36 / 212 | 155 / 1,185 | 163 / 1,632 | 640 / 1,934 | 1,269 / 2,021 | 2,058 / 2,061 | 2,102 / 2,090 |
| L-infinity | 28 / 191 | 117 / 1,012 | 121 / 1,235 | 469 / 1,481 | 932 / 1,521 | 1,479 / 1,526 | 1,468 / 1,480 |

Dividing is 1.6-10.5 times faster below 512 queries and level from 512. On a million vectors the CPU is
then level with the GPU up to 4 queries and slower from 8 ([TUNING](TUNING.md#exact-search-gpu-or-cpu)),
so the gain matters most without a GPU and on smaller collections.

**L2, cosine and inner product: NumPy's BLAS and a Rust top-k** (`blas_l2_*.txt`,
`ip_blas_glove_raw.txt`):

| Dataset, metric, queries | FAISS flat | siann, default tiles | Speed-up | Best tiles in the sweep |
| --- | ---: | ---: | ---: | ---: |
| SIFT, L2, 1,000 | 0.382 s | 0.220 s (512 x 8,192) | **1.74x** | 1.77x (1,000 x 8,192) |
| GloVe, L2, 1,000 | 0.463 s | 0.239 s (512 x 8,192) | **1.94x** | 1.98x (1,000 x 8,192) |
| SIFT, L2, 100 | 0.107 s | 0.036 s (100 x 32,768) | **3.00x** | 3.29x (100 x 65,536) |
| GloVe, L2, 100 | 0.130 s | 0.036 s (100 x 32,768) | **3.56x** | 3.88x (100 x 65,536) |
| raw GloVe, inner product, 1,000 | 0.256 s | 0.273 s | 0.94x | 1.08x (512 x 16,384) |
| raw GloVe, inner product, 100 | 0.108 s | 0.040 s | **2.70x** | 3.11x (100 x 32,768) |

- **The tile size decides it.** Products of 4-8 million values (16-32 MB) are fast; smaller ones pay
  per-call overhead (128 x 8,192: 0.60x FAISS on SIFT), larger ones fall out of cache (1,000 x 16,384:
  1.11x). The default keeps the product near 2^22 values (a query tile of up to 512). The sweep is not
  smooth (128 x 65,536: 0.93x on SIFT, 1.56x on GloVe), so the default is a starting point to sweep.
- **The multiply is most of the time** (0.14-0.16 s of 0.22-0.24 s for 1,000 queries).
- **FAISS's inner product is cheaper than its L2** (0.29 against 0.46 s on GloVe, no norms to add),
  leaving less to win on 1,000 queries.
- **Batches below 100 queries** are outside the measurements; there a multiply has little to reuse.

### A matrix multiply in Rust

*Reproduce with `numpy_gemm.py` and `faer_gemm/` (`cargo run --release`), `gemm_*.txt`; `cpu_blas.py` (on Linux
with siann built with the openblas feature: `SIANN_OPENBLAS_DIR` naming a static OpenBLAS), `cpu_blas_*.txt`.*

Exact L2 and inner product on the CPU rest on a matrix multiply, a tile of m queries against blocks of the
base, which siann leaves to NumPy's BLAS. faer, a matrix multiply in safe Rust on every core, on the same
shapes (blocks of 0.5-3.3 million products), GFLOP/s, BLAS / faer:

| Queries per tile (m) | Mac, Accelerate: d 128 | d 1,536 | Linux, OpenBLAS: d 128 | d 1,536 |
| ---: | --- | --- | --- | --- |
| 1 | 35.8 / 25.6 (1.40x) | 54.9 / 35.4 (1.55x) | 58.4 / 7.4 (7.9x) | 61.3 / 5.9 (10.4x) |
| 10 | 212 / 71 (3.01x) | 302 / 256 (1.18x) | 145 / 24 (6.1x) | 140 / 98 (1.43x) |
| 100 | 1,406 / 458 (3.07x) | 1,632 / 325 (5.03x) | 348 / 174 (2.0x) | 345 / 98 (3.5x) |
| 512 | 941 / 575 (1.64x) | 2,145 / 642 (3.34x) | 398 / 350 (1.14x) | 400 / 339 (1.18x) |

Linux is an ARM container on the Mac (Docker, 4 CPUs). BLAS is faster at every shape, 1.2-5.0 times on the
Mac, whose Accelerate uses the chip's matrix units, and 1.1-10.4 times on Linux, most for single queries
and small batches. `OPENBLAS_THREAD_TIMEOUT=4` leaves the multiply alone unchanged; it matters when Rust
code follows on the same cores ([On Linux](#on-linux)).

Exact L2 search through each, SIFT1M, k = 10, queries per second, each query searched once (`cpu_blas.py`;
`cpu_blas_*.txt`): siann's Rust kernel, the products by NumPy's BLAS ranked in Rust, and the BLAS siann's Rust
code calls (what siann runs): Accelerate on the Mac (from 10 queries), the static single-threaded OpenBLAS on
Linux (`cpu_blas_linux_openblas*.txt`, a build with the openblas feature):

| Machine | Path | 1 | 10 | 100 | 1,000 |
| --- | --- | ---: | ---: | ---: | ---: |
| M3 Max | siann's Rust kernel | **189** | 851 | 1,300 | 1,461 |
| | NumPy's BLAS (Accelerate) | 150 | 891 | 3,322 | **4,719** |
| | Accelerate from Rust | 150 | 876 | **3,382** | 4,711 |
| Linux, 4 ARM CPUs | siann's Rust kernel | 115 | 386 | 367 | 459 |
| | NumPy's BLAS (OpenBLAS) | **196** | **505** | **1,105** | **1,303** |
| | the same, NumPy imported before siann | 196 | 463 | 929 | 1,018 |
| | OpenBLAS from Rust | **215** | **706** | **1,227** | 1,300 |
| | the same, NumPy imported before siann | 213 | 702 | 1,228 | 1,299 |

BLAS leads 2.5-3.2 times from 100 queries; Accelerate from Rust runs as fast as through NumPy, and on the Mac
siann's kernel leads at one query. On Linux OpenBLAS from Rust is 1.1-1.4 times NumPy's path up to 100 queries
and level at 1,000. With NumPy imported first, NumPy's OpenBLAS threads spin after each call and cost its path
8-22% (`OPENBLAS_THREAD_TIMEOUT` below); OpenBLAS from Rust, single-threaded inside siann's threads, is
unaffected.

## Framework built-in operations

*Reproduce with `backends.py`.*

What a user of each framework would write: L2 as norms minus twice a matrix multiply, L1 as a
broadcast absolute difference (MLX) or `torch.cdist` (PyTorch), then the framework's top-k.
1,000,000 x 128 Gaussian vectors, 1,000 queries:

| Backend | L2 | vs FAISS | L1 | vs FAISS |
| --- | ---: | ---: | ---: | ---: |
| FAISS flat (CPU) | 0.39 s | 1.00x | 1.82 s | 1.00x |
| MLX built-in (GPU) | 0.65 s | 0.60x | 7.20 s | 0.25x |
| MLX compiled (GPU) | 0.63 s | 0.61x | 4.37 s | 0.42x |
| PyTorch built-in (MPS) | 0.70 s | 0.55x | 4.72 s | 0.39x |
| PyTorch built-in (CPU) | 1.10 s | 0.35x | 4.52 s | 0.40x |
| MLX built-in (CPU) | 6.8 s | 0.06x | 32.5 s | 0.06x |

The ratios hold on SIFT1M and GloVe-100 (0.34-0.65x on the GPU). Built-in operations lose to FAISS's CPU
everywhere, on the GPU too: the GPU's advantage comes entirely from custom kernels.

## mlxvs as a plug-in on the Mac

[mlxvs](https://github.com/mikepapadim/mlxvs) runs NVIDIA cuVS's methods on MLX (L2, cosine and inner product).
siann needs none of it; installed (`pip install siann[mlxvs]`), it changes two things, each measured where it
is used:

- **Graph builds are 2.4-3.3 times faster** on the GPU, the graphs close in quality: for recall 0.95 siann's
  needs a search 3-9% wider ("Building graphs").
- **Its GPU graph search joins siann's,** each calibrated and timed by batch size: on the same graph, mlxvs's
  leads siann's in batches of 100 on Music-100 and GloVe (1.2-1.7 times), siann's from 1,000 queries (1.1-2.5
  times; "Graph search on Apple's GPU"), so with mlxvs installed batches of about 100 go to its search.

siann's exact search and IVF use none of mlxvs.

## FAISS's Metal path on the GPU

*Reproduce with `faiss_metal.py --stage exact|ivf --dataset sift|glove|music100`, `--chunk` setting the
queries per call; `--stage tiny --metric l1|linf` for the metrics it refuses.*

FAISS 1.16's Mac builds run its flat and IVF indexes on the GPU through Metal (`index_cpu_to_gpu`), for L2
and inner product only. Its GPU memory is counted outside the process, about 4 GB per exact-search call of
1,000 queries against a million vectors, returned only when the process ends, so exact search runs in calls
of at most 1,000 queries (one of 10,000 would need over 40 GB, and froze this 64 GB machine); the IVF runs
in calls of up to 10,000.

**Exact search,** queries per second, FAISS's GPU and CPU (`faiss_metal_*_exact_*.txt`), against siann's GPU
(`mlxvs_*.txt`, where siann's exact search was timed in the same runs); FAISS's GPU returns exactly its CPU's
neighbors in every run:

| Dataset | Batch | FAISS GPU | FAISS CPU | siann's GPU |
| --- | --- | ---: | ---: | ---: |
| SIFT, L2 | 100 | 3,963 | | 10,722 |
| SIFT, L2 | 10,000 (FAISS: calls of 1,000) | 4,222 | 2,789 | 23,811 |
| GloVe, cosine | 100 | 3,527 | 771 | 10,139 |
| GloVe, cosine | 10,000 (FAISS: calls of 900) | 3,387 | 2,070 | 20,396 |
| Music-100, inner product | 100 | 4,217 | 1,100 | 11,521 |
| Music-100, inner product | 10,000 (FAISS: calls of 1,000) | 4,392 | 4,607 | 16,238 |

**IVF-Flat** (4,000 lists from FAISS's own k-means, float32 lists), queries per second at each nprobe
(`faiss_metal_*_ivf_*.txt`; recall@10 on 10,000 queries):

| Dataset | nprobe | Recall: GPU / CPU | Single queries: GPU / CPU | Batches of 100: GPU / CPU | 10,000: GPU / CPU |
| --- | ---: | --- | ---: | ---: | ---: |
| SIFT | 16 | 0.840 / 0.840 | 2,527 / 11,351 | 34,839 / 43,905 | 121,760 / 46,457 |
| SIFT | 64 | 0.973 / 0.973 | 2,348 / 4,280 | 24,890 / 12,495 | 37,719 / 12,689 |
| GloVe | 64 | 0.840 / 0.840 | 607 / 2,065 | 13,416 / 14,237 | 38,559 / 15,127 |
| GloVe | 256 | **0.915 / 0.932** | 408 / 938 | 7,567 / 4,058 | 10,273 / 4,182 |
| Music-100 | 16 | 0.933 / 0.933 | 665 / 3,746 | 25,784 / 86,322 | 153,723 / 114,862 |
| Music-100 | 64 | 0.978 / 0.978 | 655 / 2,635 | 14,263 / 27,941 | 46,295 / 34,045 |

- **siann's GPU exact search is 2.7-6.0 times FAISS's GPU** (inner product in batches of 10,000: 3.5 times
  FAISS's CPU, its faster there). FAISS has no graph index on the Mac's GPU (its CAGRA runs only on CUDA).
- **FAISS's best approximate path on the Mac is its HNSW on the CPU:** at matched recall its GPU IVF is no
  faster in any case measured (batches of 10,000: SIFT 37,719 against compressed HNSW's 153,710; GloVe
  38,559 against 40,092; Music-100 153,723 against 291,948).
- **FAISS's GPU can return worse neighbors than its CPU.** On GloVe from nprobe 128 its GPU IVF finds
  fewer true neighbors than the same index on the CPU (0.880 against 0.891 at 128, 0.915 against 0.932 at
  256, in batches of 10,000); on SIFT and Music-100, and on GloVe below 128, the two agree within 0.001.
- **Single queries:** FAISS's GPU IVF answers 2,300-2,500 SIFT queries per second, level with siann's GPU
  IVF, but its own CPU is faster still (4,280-11,351), as siann's is.

## The graph index

siann's graph index ([IMPLEMENTATION](IMPLEMENTATION.md#graph-approximate-search)): CAGRA graphs of 32
links per vector, built by siann's own builder (or a plug-in's, where installed), searched by siann's Rust code
on the CPU and its own kernels on the GPU.

### Building graphs

*Reproduce with `graph_build.py --dataset sift|music100|glove` (and `--dataset sift --builder siann --knn-nprobe 64`); on a machine without a GPU,
`graph_build.py --dataset sift --only-siann`; cuVS's graph with `benchmarks/colab/cuvs_cagra.ipynb`.*

Three builders' graphs over the same vectors, each searched by siann's CPU search on 2,000 queries, against
exact search: the search width (ef) at which each reaches recall@10 0.95, and the queries per second there,
on all 16 threads of an M3 Max (`graph_build_*.txt`, `cuvs_cagra_t4.txt`):

| Dataset | Graph | Built in | Width for 0.95 | Queries per second at 0.95 |
| --- | --- | ---: | ---: | ---: |
| SIFT1M | siann's | 10.9 s | 39.8 | 329,177 |
| | mlxvs's | 4.5 s | 36.6 | 354,236 |
| | cuVS's (a T4) | 7.0 s | 46.5 | 287,027 |
| Music-100 | siann's | 16.3 s | 58.6 | 185,786 |
| | mlxvs's | 5.0 s | 57.0 | 183,296 |
| GloVe-100 | siann's | 16.8 s | recall 0.896 at 256 | |
| | mlxvs's | 6.5 s | recall 0.886 at 256 | |

- **mlxvs builds 2.4-3.3 times faster on the GPU; the graphs are close.** For recall 0.95 siann's needs a
  search 9% wider than mlxvs's on SIFT1M (7% fewer queries per second) and 3% wider on Music-100 (as fast),
  and a narrower one than cuVS's own graph on SIFT1M; on GloVe siann's reaches a little higher. siann's build spends most of its time finding
  each vector's 64 nearest (6.1 s of SIFT1M's 10.9 s, 11-12 s of Music-100's and GloVe's).
- **The first step can be rough:** each vector's 64 nearest found with 16 lists probed holds 78% of the true
  ones on SIFT1M (83% on Music-100, 64% on GloVe), and the pruned graph reaches 0.95 at a width of 40, against
  35.5 from 64 lists probed (96%), whose graph is 9% faster there but takes twice as long to build: 21.2 s
  against 10.9 s (`graph_build_sift_nprobe64.txt`).
- **On a machine without a GPU,** 4 Linux CPUs, SIFT1M's graph took 49.9 s (k-means 20 s, the nearest
  neighbors 23 s, the pruning 6.7 s) and needs the same width, 39.4 (`graph_build_sift_linux_cpu.txt`).
  Inside `siann.Index` the IVF already exists, so the graph adds about 30 s there.
- **GloVe is hard for graphs at this degree:** neither builder's graph reaches 0.95 by ef 256, and an
  index over GloVe routes to its IVF instead.

### Growing a graph

*Reproduce with `graph_extend.py` (`graph_extend.txt`); `graph_extend.py --mlxvs` (`graph_extend_mlxvs.txt`).*

A graph over SIFT's first 200,000 vectors grown to 300,000 by ten merges of 10,000, each linking the new vectors
in by siann's extend, against a graph siann built over all 300,000 at once; from siann's own graph, and from
cuVS's (built on a T4 by `cuvs_export.py`, pruned to 32 links by siann). Searched by siann's graph search on the
M3 Max's CPU (float32 rows): the narrowest width reaching recall@10 0.95 and 0.99 on 1,000 of SIFT's queries,
recall and queries per second at that width on 2,000 others.

| Graph at 300,000 | Built or grown in | 0.95: width, recall, single / batches of 100 | 0.99: width, recall, single / batches of 100 | Vectors no link reaches |
| --- | --- | --- | --- | ---: |
| Rebuilt by siann | 2.43 s | 40, 0.963, 11,771 / 68,372 | 96, 0.993, 6,456 / 54,104 | 0 |
| siann's, extended 10 times | 0.37-0.42 s a merge | 40, 0.955, 13,126 / 114,010 | 112, 0.991, 6,090 / 53,801 | 0 |
| cuVS's, extended 10 times | 0.37-0.41 s a merge | 40, 0.962, 12,187 / 100,259 | 96, 0.992, 6,581 / 55,747 | 0 |

- **A merge costs about 0.4 s,** growing with the vectors added rather than the graph's size; a rebuild grows with
  the whole graph (2.4 s here, 11-17 s for a million vectors: [Building graphs](#building-graphs)).
- **The extended graphs search as fast as a rebuilt one** at recall 0.95 (the same width), and at 0.99 from cuVS's
  graph; from siann's own, the width at 0.99 is 112 against 96, single queries 0.94 times as fast.
- **Every vector stays reachable:** a vector whose last link in was replaced by nearer new ones is linked back.
- **On a graph mlxvs built,** grown the same way once by mlxvs's own extend and once by siann's (`--mlxvs`, the same
  starting graph): 0.38-0.47 s and 0.36-0.42 s a merge; at recall 0.95 mlxvs's needs width 48 (9,650 single
  queries per second, 86,126 in batches of 100), siann's 40 (13,086 and 102,733); at 0.99 both need 112, 5,345
  and 44,631 against 5,997 and 52,340; no vector unreached in either. siann's extend grows every graph, mlxvs's
  included.

### Graph search on Apple's GPU

*Reproduce with `metal_graph.py --dataset sift|music100|glove` (and `--dataset sift --spread`, `--slots 2`,
`--slots 16`).*

siann's own GPU graph search (Metal, on MLX) against mlxvs 0.16.1's, on the same graph (mlxvs's build) and the
same rows (bytes for SIFT, float16 otherwise), at the same widths, on an M3 Max; each of 10,000 queries
searched once, both on the GPU (`metal_graph_*.txt`). siann's queries per second as a multiple of mlxvs's:

| Dataset | Width | Recall, siann / mlxvs | Batches of 100 | Batches of 1,000 | Batches of 10,000 |
| --- | ---: | --- | ---: | ---: | ---: |
| SIFT1M | 32 | 0.937 / 0.932 | 0.85x | **1.61x** | **2.20x** |
| | 64 | 0.979 / 0.979 | 1.03x | **2.05x** | **2.45x** |
| | 128 | 0.994 / 0.994 | **1.10x** | **1.97x** | **2.34x** |
| Music-100 | 32 | 0.921 / 0.906 | 0.65x | **1.46x** | **2.11x** |
| | 64 | 0.952 / 0.950 | 0.74x | **1.69x** | **2.27x** |
| | 128 | 0.979 / 0.975 | 0.83x | **1.61x** | **2.26x** |
| GloVe-100 | 32 | 0.656 / 0.599 | 0.58x | **1.21x** | **1.43x** |
| | 64 | 0.755 / 0.728 | 0.58x | **1.25x** | **1.34x** |
| | 128 | 0.830 / 0.820 | 0.59x | **1.13x** | **1.41x** |

- **From 1,000 queries per call siann's search leads, 1.1-2.5 times,** at the same or higher recall: its
  recall at a width is mlxvs's or above (on GloVe 0.01-0.06 above), so at matched recall its lead is larger.
- **In batches of 100 mlxvs's leads on Music-100 and GloVe, 1.2-1.7 times.** siann runs one simdgroup of 32
  threads per query, which 100 queries leave mostly idle on a 40-core GPU. This is what installing mlxvs gains
  in search: siann times both searches and routes each batch size to the faster.
- **What made it fast:** each lane computing its own candidate's whole distance, rather than the 32 lanes
  sharing each candidate's coordinates and summing across them, is 1.7-3.4 times faster
  (`metal_graph_sift_spread.txt`); a table of the computed vectors with 4 slots per kept candidate, in
  threadgroup memory, is 1.05-1.33 times faster than 2 slots, and 1.2-1.7 times faster than 16 at widths 64
  and 128 in batches of 10,000 (0.92 times at width 32): threadgroup memory per query sets how many queries
  share a GPU core (`metal_graph_sift_slots*.txt`).

### The graph on Linux CPUs

*Reproduce with `OPENBLAS_THREAD_TIMEOUT=4 cpu_graph.py --dataset sift|music100 --build-index` (on Linux).*

On 4 Linux CPUs (a Docker machine on the M3 Max, no GPU), with siann's index and graph built there by siann's
own builder, against FAISS's HNSW there, OpenBLAS's threads set to sleep for both (`cpu_graph_built_linux.txt`):

| Dataset | Batch 1 | 10 | 100 |
| --- | ---: | ---: | ---: |
| SIFT1M: siann / FAISS HNSW (bytes) | 17,728 / 15,339 (**1.16x**) | 35,841 / 42,819 (0.84x) | 53,096 / 53,796 (0.99x) |
| Music-100: siann / FAISS HNSW | 13,751 / 17,642 (0.78x) | 40,953 / 43,756 (0.94x) | 93,370 / 52,392 (**1.78x**) |

On Linux Music-100's batches of 10 and 100 go to the IVF with its coarse step through BLAS, and its single
queries to the graph, which there the IVF's single-threaded scan beats (15,700 against 12,600 per second
measured directly, `search_overhead.py`): routing's timing of single queries on that machine does not match
what a stream of different queries gets, and siann's single queries trail FAISS's by that much.

### Graphs for L1 and L-infinity

*Reproduce with `graph_build.py --dataset sift --metric l1 --ivf` and `--metric linf --ivf`.*

siann's builder and CPU search work by any metric, so an index by L1 or L-infinity gets a graph too, which
neither mlxvs nor cuVS offers. On SIFT1M, against siann's own IVF on the CPU, both searching 2,000 queries on
16 threads (`graph_build_sift_l1.txt`, `graph_build_sift_linf.txt`):

- **L1:** at recall 0.95 the graph runs at 242,482 queries per second (ef 61), the IVF at 38,920
  (nprobe 54): **6.2 times** as fast. The graph was built in 20.1 s.
- **L-infinity:** neither reaches 0.95 in the widths tried (the graph 0.864 at ef 256, the IVF 0.770 at
  nprobe 128), and at matched recall the graph is again about 6 times as fast (around 0.77: 124,000
  against 19,000 queries per second). SIFT's integer coordinates make L-infinity distances tie massively,
  and recall counted by matching ids misses the ties; siann's calibration counts them as found, so it
  reaches a target at a smaller width than these figures suggest.

### Calibration on new queries

*Reproduce with `graph_calibration.py --dataset music100`.*

How well a recall target calibrated on 1,000 queries holds on 9,000 others, on Music-100 at target 0.95,
each recall with its standard error over the queries (`graph_calibration_music100.txt`):

| Search | Width calibrated | On the 1,000 calibration queries | On 9,000 others |
| --- | ---: | --- | --- |
| IVF | nprobe 25 | 0.950 ± 0.004 | 0.947 ± 0.001 |
| Graph on the CPU | ef 57 | 0.950 ± 0.006 | 0.957 ± 0.002 |
| Graph on the GPU | itopk 63 | 0.951 ± 0.006 | 0.951 ± 0.002 |

- **The target holds on average,** within a few thousandths either way: the calibration sample itself
  estimates recall to about ±0.004 for the IVF and ±0.006 for the graph, whose recall varies more from query
  to query, and siann takes the smallest width at which the sample reaches the target.
- **Each build's graph differs a little** (mlxvs's build is not deterministic), and with it the width
  calibrated, so where recall lands within that spread varies from one build to the next.
- **A margin makes the target a floor rather than an average,** at the cost of a wider search: for the graph
  on the CPU, the target plus 0.005 calibrates to ef 62 (0.960 on the others) and plus 0.01 to ef 70 (0.964),
  against ef 57. siann leaves the margin to the target, so that `recall=0.96` buys it.

## Exact search on NVIDIA GPUs

*Reproduce with `benchmarks/colab/nvidia_exact.ipynb` or `nvidia_all.ipynb` (Kaggle or Colab, a T4;
`nvidia_exact.py`, which they embed).*

`siann.Index(xb, metric, backend="torch")` on CUDA, pinned to the GPU, against FAISS 1.14's GPU brute force
(`GpuIndexFlat`, the base kept on the GPU), on 200,000 Gaussian vectors of 128 dimensions, k = 10, on a Tesla
T4 (Kaggle); queries per second, distinct queries in each call (`nvidia_all_t4.txt`, siann 1.0.0):

| Metric | Batch | siann | FAISS | Ratio |
| --- | ---: | ---: | ---: | ---: |
| L2 | 1 | 757 | 817 | 0.93x |
| | 100 | 29,607 | 34,615 | 0.86x |
| | 1,000 | 49,598 | 44,313 | **1.12x** |
| Inner product | 1 | 982 | 1,085 | 0.91x |
| | 100 | 27,460 | 35,163 | 0.78x |
| | 1,000 | 49,120 | 45,783 | **1.07x** |
| Cosine | 1 | 968 | 1,097 | 0.88x |
| | 100 | 26,933 | 35,031 | 0.77x |
| | 1,000 | 48,260 | 46,328 | **1.04x** |
| L1 | 1 | 410 | 326 | **1.26x** |
| | 100 | 9,922 | 8,769 | **1.13x** |
| | 1,000 | 16,057 | 10,909 | **1.47x** |
| L-infinity | 1 | 411 | 326 | **1.26x** |
| | 100 | 9,955 | 8,690 | **1.15x** |
| | 1,000 | 15,568 | 10,841 | **1.44x** |

- **The same neighbors:** siann's GPU results equal its CPU's on every metric, and hold every one of FAISS's.
- **L1 and L-infinity lead at every batch size,** through siann's Triton kernel, which computes a tile of
  distances and keeps each query's best k in registers, so no distance matrix is written; FAISS has no
  matrix-multiply form for them either.
- **L2, inner product and cosine** are cuBLAS's matrix multiply (`torch.matmul`), as FAISS's are, then siann's
  Triton selection: FAISS leads up to batches of 100, siann from 1,000. At 1,000 queries per call `Index.search`
  takes 21.0 ms: the product 14.9 ms, the selection 6.2 ms.
- **Where L2's time goes,** milliseconds per batch, the GPU synchronized:

| Batch | The product q.x | torch.addmm (with the norms) | torch.topk over the matrix | siann's selection | Index.search |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.48 | 0.48 | 0.13 | 0.50 | 1.04 |
| 100 | 1.21 | 1.75 | 2.56 | 1.76 | 3.55 |
| 1,000 | 14.92 | 22.50 | 23.87 | 6.24 | 21.00 |

  The choices that follow from it are in [BACKENDS](BACKENDS.md#pytorch-cuda).

## The IVF on NVIDIA GPUs

*Reproduce with `benchmarks/colab/nvidia_ivf.ipynb` or `nvidia_all.ipynb` (Kaggle or Colab, a T4;
`nvidia_ivf.py` and `nvidia_graph.py`, which they embed).*

siann's IVF on a Tesla T4 (Kaggle), on the lists `siann.Index(xb, "l2", backend="torch", recall=target,
kind="ivf", calibration_queries=...)` builds over SIFT's first 200,000 vectors (1,789 lists, stored as bytes),
nprobe calibrated on 1,000 of SIFT's queries and recall tested on the other 9,000; k = 10, queries per second,
distinct queries in each call (`nvidia_all_t4.txt`, siann 1.0.0). Two scans of the same lists: siann's Triton
kernel (what siann runs), and PyTorch's built-in operations, each query's probed lists gathered into one block.
FAISS 1.14's GPU IVF has as many lists and the smallest nprobe reaching siann's recall. Both scans return the CPU
IVF's neighbors on every metric (checked on the T4).

| Search | Recall | 1 query | Batches of 100 | Batches of 1,000 |
| --- | ---: | ---: | ---: | ---: |
| siann's IVF on the GPU, Triton scan, nprobe 36 | 0.953 | 2,147 | **153,107** | **257,216** |
| The same lists, PyTorch's built-in operations | 0.953 | 1,309 | 4,257 | 4,357 |
| siann's IVF on the CPU, nprobe 36 | 0.953 | 3,957 | 13,898 | 15,277 |
| FAISS's GPU IVF, nprobe 36 | 0.954 | **7,862** | 84,717 | 94,177 |
| siann's IVF on the GPU, Triton scan, nprobe 84 | 0.990 | 2,119 | **97,365** | **129,999** |
| The same lists, PyTorch's built-in operations | 0.990 | 971 | 1,860 | 1,873 |
| siann's IVF on the CPU, nprobe 84 | 0.990 | 3,073 | 8,023 | 8,347 |
| FAISS's GPU IVF, nprobe 82 | 0.990 | **6,538** | 40,602 | 42,631 |

- **Against FAISS's GPU IVF,** at the same recall: 1.81x and 2.73x at 0.95, 2.40x and 3.05x at 0.99, in batches
  of 100 and 1,000.
- **Single queries are FAISS's:** 6,500-7,900 per second, against siann's GPU IVF at about 2,100 (a call's fixed
  cost over one query) and its CPU IVF at 3,100-4,000 on Kaggle's CPU (0.47-0.50x). siann's graph on the CPU
  leads there ([Graphs on NVIDIA GPUs](#graphs-on-nvidia-gpus)).
- **The Triton scan is 36-69x the built-in operations** in batches, which gather each query's probed lists,
  padded to the longest, into one tensor before computing a distance.
- **Against the graph** on the same GPU: the IVF leads at 0.95 (257,216 against 211,005 in batches of 1,000) and
  the two are level at 0.99; `siann.Index` times both and routes each batch size to the faster.
- **The graph build's step,** each vector's 64 nearest (k = 65, nprobe 16): 213,478 vectors per second through
  the Triton scan against 19,657 by exact search on the GPU, 0.9 s against 10.2 s for all 200,000; the IVF's
  rough graph holds 0.793 of the true 64 nearest, which the pruning makes up for ("Building graphs").

## Graphs on NVIDIA GPUs

*Reproduce with `benchmarks/colab/nvidia_graph.ipynb` or `nvidia_all.ipynb` (Kaggle or Colab, a T4;
`nvidia_graph.py`, which they embed).*

`siann.Index(xb, "l2", backend="torch", recall=target, kind="graph", calibration_queries=..., graph_builder="siann",
graph_search="siann")` on a Tesla T4 (Kaggle), SIFT's first 200,000 vectors, calibrated on 1,000 of SIFT's queries
and tested on the other 9,000; each path pinned (`path="gpu-graph"`, `path="cpu-graph"`), k = 10, queries per
second, distinct queries in each call (`nvidia_all_t4.txt`, siann 1.0.0). FAISS 1.14's GPU IVF has as many lists
(1,789) and the smallest nprobe reaching the recall siann's GPU search reached; its GPU CAGRA (`GpuIndexCagra`),
in FAISS's builds with cuVS, was not measured.

| Search | Recall | 1 query | Batches of 100 | Batches of 1,000 |
| --- | ---: | ---: | ---: | ---: |
| siann's graph on the GPU, target 0.95 (width 27) | 0.951 | 2,368 | **116,856** | **211,005** |
| siann's graph on the CPU, target 0.95 (ef 27) | 0.951 | **11,937** | 36,529 | 41,885 |
| FAISS's GPU IVF, nprobe 35 | 0.952 | 7,823 | 86,940 | 97,304 |
| siann's graph on the GPU, target 0.99 (width 63) | 0.990 | 1,454 | **82,055** | **135,808** |
| siann's graph on the CPU, target 0.99 (ef 64) | 0.990 | **6,722** | 21,253 | 23,276 |
| FAISS's GPU IVF, nprobe 81 | 0.990 | 6,462 | 41,162 | 43,470 |
| siann's exact search on the GPU | 1.000 | 947 | 28,668 | 48,849 |
| FAISS's GPU brute force (`GpuIndexFlatL2`) | 1.000 | 1,029 | 37,006 | 51,523 |

- **Against FAISS's GPU IVF,** at the same recall: 1.34x and 2.17x at 0.95, 1.99x and 3.12x at 0.99, in batches
  of 100 and 1,000, on the GPU; single queries on the CPU, 1.53x and 1.04x. The graph's lead in batches grows with
  recall, as the IVF's work does faster than the graph's.
- **The target holds:** calibrated on 1,000 queries, the GPU and the CPU searches each reached 0.951 and 0.990
  on the 9,000 others.
- **Against exact search** on the same GPU: 2.8-4.3x in batches.
- **The build,** in 9.5-10.0 s: the IVF (siann's k-means on the GPU, 0.8 s), the graph (3.9-4.0 s: each vector's
  64 nearest through siann's IVF on the GPU, then CAGRA's pruning in Rust on the CPU), both search widths
  calibrated, and routing timed (2.3-2.7 s). Routing sent batches below 16 queries to the graph on the CPU and
  larger ones to the GPU.

## cuVS as a plug-in on NVIDIA GPUs

*Reproduce with `benchmarks/colab/nvidia_cuvs.ipynb` or `nvidia_all.ipynb` (Kaggle or Colab, a T4;
`nvidia_cuvs.py` and `nvidia_graph.py`, which they embed).*

`siann.Index(xb, "l2", backend="torch", recall=target, kind="graph", calibration_queries=...)` on a Tesla T4
(Kaggle) with cuVS 26.06, SIFT's first 200,000 vectors, calibrated on 1,000 of SIFT's queries and tested on the
other 9,000: the graph built by cuVS (`graph_builder="auto"`, cuVS installed) or by siann
(`graph_builder="siann"`), each searched by siann's Triton search and by cuVS's (its `single_cta` algorithm, as
siann calls it), each search pinned and calibrated to the target on its own; k = 10, queries per second, distinct
queries in each call (`nvidia_all_t4.txt`, siann 1.0.0).

| Target | Graph (built in) | Search, width | Recall | 1 query | Batches of 100 | Batches of 1,000 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 0.95 | cuVS's (3.8 s) | siann's Triton, 30 | 0.951 | **2,765** | **186,299** | **339,035** |
| | | cuVS's, 30 | 0.950 | 792 | 75,233 | 311,004 |
| | siann's (4.0 s) | siann's Triton, 27 | 0.951 | **2,923** | **195,055** | **344,410** |
| | | cuVS's, 27 | 0.950 | 795 | 76,718 | 327,182 |
| 0.99 | cuVS's (0.9 s) | siann's Triton, 70 | 0.990 | **1,569** | **99,125** | 146,314 |
| | | cuVS's, 69 | 0.990 | 606 | 56,687 | **155,572** |
| | siann's (3.9 s) | siann's Triton, 63 | 0.990 | **1,593** | **109,712** | 181,369 |
| | | cuVS's, 63 | 0.990 | 659 | 64,167 | **189,979** |

- **siann's search leads single queries 2.4-3.7 times and batches of 100 1.7-2.5 times;** in batches of 1,000
  the two are within 10% (siann's ahead at 0.95, cuVS's at 0.99). With cuVS installed, siann times both and
  routes each batch size to the faster: here batches from 4,096 queries to cuVS's search.
- **siann's graph needs a narrower search for the same recall** (27 against 30, 63 against 69-70), so both
  searches run faster on it; the fastest at 0.99 in batches of 1,000 is cuVS's search on siann's graph.
- **Builds:** siann's graph in 3.9-4.0 s (each vector's 64 nearest through siann's IVF on the GPU), cuVS's in
  3.8 s, then 0.9 s in the same process.
- **cuVS's other search algorithms** at the same widths: `multi_cta` 0.69-0.96 times `single_cta`'s speed in
  batches; `auto` the same as `single_cta`. siann pins `single_cta`, since `auto` chooses by batch size and a
  width calibrated through it did not hold at another batch size.
- **The targets hold** for every search on both graphs, and cuVS searches siann's graphs, given to it through
  `cagra.from_graph`, for L2, inner product and cosine (the check at the start of the run).

## On Linux

*Reproduce with the `x86_bench.yml` workflow (Actions, CPU benchmark on Linux, Run workflow), which runs
`x86_cpu.py` on GitHub's Linux runners; raw output in `results/x86_cpu_linux_*.txt`.*

siann's CPU path against FAISS on GitHub's Linux runners, 4 threads each: an AMD EPYC 7763 (x86-64) and an
unnamed ARM processor. The data are synthetic, as the datasets are too large for a runner: 200,000 vectors
of 128 dimensions from 100 clusters in 16 dimensions, projected so that an IVF at recall 0.95 probes 9 of
1,789 lists, as on SIFT, and 1,000 queries from the same clusters; siann's exact neighbors are FAISS's in
every case. siann is built as its wheels are, with its own single-threaded OpenBLAS; FAISS uses its own, its
threads set to sleep after each call (`OPENBLAS_THREAD_TIMEOUT=4`). Each figure is one pass on a shared machine,
and passes differ by up to about 30%, so read differences of that size as noise.

Exact search, siann's queries per second as a multiple of FAISS's flat index, by batch size:

| Metric | x86-64: 1 | 10 | 100 | 1,000 | ARM: 1 | 10 | 100 | 1,000 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L2 | 4.28 | 1.77 | 1.22 | 1.01 | 3.47 | 1.71 | 1.30 | 1.10 |
| inner product | 2.49 | 1.52 | 1.05 | 0.85 | 2.48 | 1.39 | 1.07 | 0.94 |
| L1 | 2.05 | 3.02 | 2.65 | 2.90 | 1.97 | 1.94 | 1.68 | 2.11 |
| L-infinity | 19 | 28 | 30 | 34 | 16 | 17 | 14 | 18 |

Approximate search by L2, through siann's IVF on the CPU (each batch size routed among the IVF's CPU scans):
`siann.Index(recall=0.95, kind="ivf")` calibrated on 1,000 separate queries reaches recall 0.962 at nprobe 9. (With its graph, on real datasets, see [Against FAISS on a
Mac, by path](#against-faiss-on-a-mac-by-path).) FAISS's IVF-Flat, on the same number of lists, reaches 0.972 at nprobe 10, and its HNSW
(M 32) 0.968 at efSearch 12, the first settings at or above siann's recall. siann's queries per second as a
multiple of each:

| Against | x86-64: 1 | 10 | 100 | 1,000 | ARM: 1 | 10 | 100 | 1,000 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IVF-Flat | 4.06 | 0.84 | 0.69 | 0.91 | 3.10 | 0.67 | 0.57 | 0.60 |
| FAISS HNSW | 0.47 | 0.44 | 0.62 | 0.81 | 0.38 | 0.34 | 0.39 | 0.46 |

On these 4-thread machines siann's IVF leads FAISS's on single queries, 3.1-4.1 times, and trails it from 10
queries (0.57-0.91). These vectors suit a graph more than SIFT does: HNSW leads siann's IVF 1.2-2.9 times;
siann's own graph on Linux is in [The graph on Linux CPUs](#the-graph-on-linux-cpus).

**x86-64-v3.** The x86-64 wheels are compiled for x86-64-v3 (AVX2 and FMA). Built for any x86-64 processor
instead (`x86_cpu_linux_x86_64_baseline.txt`), siann runs L1 1.57-1.74x and L-infinity 1.79-2.06x slower
on this runner, and 1.9-2.4x slower on an Intel Xeon 6975P-C runner (`x86_cpu_linux_xeon_*.txt`), where
single L1 queries fall to 0.65x FAISS's speed. L2 and inner product barely change, as the BLAS (built for
several processors, chosen at run time) does their arithmetic.

## Reproducing

With [Rust](https://rustup.rs) and [uv](https://docs.astral.sh/uv/) installed, `uv sync --group bench`
builds siann, Rust extension included, with the benchmarks' dependencies (FAISS, PyTorch, h5py); the datasets go in `data/` ([DATASETS](DATASETS.md)). Then, from `benchmarks/`:

```sh
uv run --group bench python check_kernels.py                     # every kernel against NumPy
uv run --group bench python backends.py --dataset sift --q 1000  # exact search, every backend
uv run --group bench python ivf_cpu.py --dataset glove --metric l2   # IVF and HNSW
uv run --group bench python fp16_lists.py --dataset sift --storages float32,float16,uint8 --faiss
uv run --group bench python single_query.py --dataset sift --splits 1,4 --faiss
```

uv rebuilds the extension when its Rust sources change. FAISS and PyTorch cannot share a process on
macOS, so the scripts that use both run each in a process of its own. An IVF or compressed-index run
takes three to five minutes, an exact-search run on every backend about two.
