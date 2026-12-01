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
- **FAISS at its best:** its flat L2 needs `faiss.cvar.distance_compute_blas_threshold = 20` (see
  "FAISS's BLAS threshold"), and its compressed indexes need dimensions in multiples of 8 (see "List
  storage"); every comparison sets both. FAISS's Metal GPU path has a section of its own, its exact
  search run in calls of at most 1,000 queries ("FAISS's Metal path on the GPU").
- **On the GPU,** the strongest alternative is [mlxvs](https://github.com/mikepapadim/mlxvs) 0.16.1,
  which runs NVIDIA cuVS's methods on MLX (CAGRA graphs, IVF variants, exact search; L2, cosine and inner
  product, not L1 or L-infinity), measured on the same machine (see "Against mlxvs on the GPU").

## How it compares

The README's tables, summing up the sections below: queries per second of siann divided by FAISS's on the same
machine, above 1 where siann is faster; exact search returning the same neighbors, approximate search at matched
recall.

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
measured ("FAISS's Metal path on the GPU"). † FAISS's HNSW reaches at most 0.959 on GloVe (efSearch 1,024), siann
0.989-0.990: there siann is faster at higher recall.
Every path, siann's and FAISS's, at each batch size: [Against FAISS on a Mac, by path](#against-faiss-on-a-mac-by-path).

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

What decides it:

- **Batch size:** the GPU pays a fixed cost per call; a graph index on the CPU touches far fewer vectors per
  query and wins small batches on SIFT-like data.
- **The data:** HNSW touches 7-9 times fewer vectors than an IVF on SIFT, 4-5 times on GloVe, where its
  scattered reads cost it the difference ("Work per query").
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
(`search(path=...)`), each query searched once; against FAISS 1.16's HNSW (M = 32, float32 and its compressed
storage: bytes on SIFT, float16 elsewhere) at the smallest efSearch up to 1,024 whose recall reaches the lowest
siann's paths reached (`mac_faiss_*.txt`). Queries per second of the fastest path on each side, its recall, and
the ratio:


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

### FAISS's BLAS threshold

*Reproduce with `faiss_blas.py`.*

FAISS 1.16 sets `faiss.cvar.distance_compute_blas_threshold` to 128,000, so with fewer queries its flat
L2 below 128 dimensions skips BLAS for a path 4-7x slower:

| Dimensions (500,000 Gaussian vectors, 1,000 queries) | 32 | 64 | 96 | 112 | 127 | 128 | 192 | 256 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FAISS flat L2, default | 0.184 s | 0.453 | 0.803 | 1.002 | 1.209 | 0.177 | 0.200 | 0.230 |
| Threshold 20 | 0.156 s | 0.185 | 0.159 | 0.166 | 0.172 | 0.170 | 0.205 | 0.232 |

On GloVe-100, 2.90 s by default and 0.419 s at 20, with the same neighbors. L1 and 128 dimensions are
unaffected; HNSW does not use flat search.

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

### The IVF with built-in operations

*Reproduce with `builtin_ivf.py --dataset sift --metric l2|l1`; `builtin_ivf_sift_*.txt`.*

The IVF written with each framework's built-in operations only (a matrix multiply or broadcast difference
for the coarse step, each query's candidates gathered from its lists, partial selections), against the
same IVF on siann's kernels with siann's routes, on the same 4,000 lists of SIFT1M, 10,000 queries; the
same neighbors either way. The custom IVF's queries per second as a multiple of the built-in one's, at
nprobe 16 (recall 0.84 for L2, 0.81 for L1) and 64 (0.97, 0.96):

| Framework, metric, nprobe | Batch 1 | 10 | 100 | 1,000 | 10,000 |
| --- | ---: | ---: | ---: | ---: | ---: |
| MLX, L2, 16 | 1.43 | 1.70 | 4.00 | 9.78 | 22.4 |
| MLX, L2, 64 | **0.76** | 1.45 | 4.57 | 18.1 | 24.7 |
| PyTorch, L2, 16 | 1.58 | 2.09 | 6.98 | 17.9 | 47.9 |
| PyTorch, L2, 64 | 0.92 | 2.19 | 8.78 | 35.0 | 53.1 |
| MLX, L1, 16 | 1.22 | 2.54 | 13.1 | 36.3 | 67.0 |
| MLX, L1, 64 | **0.71** | 2.81 | 13.0 | 46.1 | 60.3 |
| PyTorch, L1, 16 | 1.38 | 2.94 | 15.9 | 45.7 | 96.4 |
| PyTorch, L1, 64 | 1.19 | 3.80 | 18.3 | 70.2 | 94.1 |

- **The kernels' value grows with the batch,** from about level on single queries to 22-96 times at 10,000:
  the built-in IVF tops out by batches of 100 (MLX: about 22,900 queries per second at nprobe 16 by L2,
  7,400 at 64), as it gathers and pads each query's candidates, where the kernels read the lists in place.
  It gains most for L1, which has no matrix-multiply form.
- **PyTorch's built-in operations trail MLX's** 1.4-2.1 times from batches of 10, so the kernels add more on
  PyTorch; with them the two run within 0.7-1.05 times of each other ([PyTorch against MLX](#pytorch-against-mlx)).
- **Single queries at nprobe 64 are faster with MLX's built-in operations** (1,274 against 970 per second by
  L2, 1,116 against 793 by L1).

## Approximate search: batches

*Reproduce with `ivf_cpu.py --dataset sift|glove --metric l2|l1`, `fp16_lists.py --faiss`,
`fine_lists.py`.*

All IVFs, siann's and FAISS's, share the same 4,000 k-means lists, so their recall at each nprobe is
identical; the GPU IVF scans query-major below 1,000 queries and list-major above. Queries per second.

**float32 lists, against FAISS's HNSW (M = 32) on float32 vectors**, at the nearest recall
(`ivf_sift_l2.txt`, `ivf_sift_l1.txt`, `ivf_glove_l2.txt`):

| Dataset | Recall: IVF / HNSW | Single queries: Rust IVF / HNSW | Batches of 100: GPU IVF / HNSW | 10,000: GPU IVF / Rust list-major / HNSW |
| --- | --- | ---: | ---: | ---: |
| SIFT L2 | 0.925 / 0.937 | 7,228 / 9,565 | 57,943 / 93,668 | 291,416 / 70,969 / 120,988 |
| SIFT L2 | 0.973 / 0.978 | 4,453 / 6,464 | 34,630 / 53,646 | 181,901 / 38,391 / 68,227 |
| SIFT L2 | 0.993 / 0.993 | 2,547 / 3,279 | 18,996 / 28,686 | 104,438 / 21,839 / 38,725 |
| SIFT L1 | 0.904 / 0.898 | 6,757 / 8,336 | 45,784 / 80,028 | 200,500 / 72,870 / 101,592 |
| SIFT L1 | 0.960 / 0.957 | 4,084 / 4,457 | 27,081 / 48,911 | 123,855 / 40,794 / 58,059 |
| SIFT L1 | 0.988 / 0.985 | 2,410 / 2,620 | 15,753 / 28,104 | 75,288 / 21,922 / 32,206 |
| GloVe | 0.780 / 0.781 | 8,186 / 5,370 | 61,870 / 47,436 | 303,593 / 77,181 / 56,904 |
| GloVe | 0.839 / 0.845 | 5,057 / 2,989 | 38,744 / 28,088 | 191,532 / 41,521 / 32,114 |
| GloVe | 0.890 / 0.892 | 2,934 / 1,614 | 22,197 / 15,853 | 113,440 / 22,981 / 17,637 |

**Compressed lists, against FAISS's compressed HNSW** (`IndexHNSWSQ`, in the same storage as siann's
lists), the strongest alternative, at the nearest recall (`faiss_sq_sift_l2.txt`,
`faiss_sq_glove_l2.txt`):

| Dataset, recall | Batch | siann | FAISS HNSW, best storage |
| --- | --- | ---: | ---: |
| SIFT, 0.973 / 0.978 | 100 | GPU uint8 93,502; Rust uint8 37,879 | **uint8 114,125** |
| SIFT, 0.973 / 0.978 | 10,000 | **GPU uint8 199,347** | uint8 153,710 |
| SIFT, 0.840 / 0.862 | 10,000 | **GPU uint8 566,410** | uint8 479,703 |
| GloVe, 0.839 / 0.843 | 100 | **GPU float16 60,559**; Rust float16 24,357 | float16 34,348 |
| GloVe, 0.711 / 0.704 | 100 | **GPU float16 118,622** | float16 95,705 |
| GloVe, 0.839 / 0.843 | 10,000 | **GPU float16 199,030** | float16 40,092 |

**Batches of 100 on SIFT, by recall,** against uint8 HNSW in the same run (uint8 lists;
`fine_lists_sift.txt`):

| Recall: siann / HNSW | siann GPU IVF (lists) | FAISS HNSW, uint8 | siann / HNSW |
| --- | ---: | ---: | ---: |
| 0.828 / 0.842 | 167,361 (4,000) | 251,083 | 0.67x |
| 0.925 / 0.925 | 118,810 (4,000) | 175,348 | 0.68x |
| 0.973 / 0.978 | 91,706 (4,000) | 109,788 | 0.84x |
| 0.993 / 0.993 | 63,130 (4,000) | 63,698 | 0.99x |
| 0.997 / 0.998 | 56,499 (8,000) | 34,124 | **1.66x** |

- **Large batches belong to the GPU's list-major scan:** 2.4-2.7x float32 HNSW on SIFT L2, 2.0-2.3x on
  SIFT L1, 5.3-6.4x on GloVe; against compressed HNSW, 1.2-1.3x on SIFT and 5.0x on GloVe.
- **Batches of about 100 favor the GPU on GloVe** (1.3-1.4x float32 HNSW, 1.2-1.8x compressed) **and HNSW
  on SIFT** below recall 0.99 (1.2-1.5x, uint8 for both); level at 0.99, siann ahead above it.
- **Compression helps HNSW as much as the IVF:** uint8 makes it 1.6-2.3x as fast on SIFT (ef 64: 60,424 to
  114,125 queries per second in batches of 100).
- **Against FAISS's own IVF on the same lists,** Rust's query-major scan is faster on single queries, most
  at low nprobe (SIFT L2 at nprobe 4: 16,705 against 3,720 per second; at 128: 2,547 against 1,224), and
  level in batches of 100. Its list-major scan is 2.2-4.0x FAISS's IVF in batches of 10,000 with float32
  lists from nprobe 16 (1.9x at nprobe 4), about 1.4x with float16, level with uint8 (38,567 against
  40,490 at nprobe 64).
- **On the CPU, list-major** is slower for single queries (it pays for grouping), wins in batches of 100
  from nprobe 64 (32 on SIFT L1), and always at 10,000.

### The IVF's k-means

*Reproduce with `kmeans_check.py --dataset sift|glove|music100` and `kmeans_check.py --dataset dbpedia
--base 100000 --nlist 1000 --queries 1000`.*

The measurements on this page use lists from FAISS's k-means; siann's own (`siann.kmeans`, the same
settings) gives the same recall within the spread between seeds, and better on Music-100. Recall@10 by
nprobe, GPU IVF, list-major scan (`kmeans_check_*.txt`):

| Dataset | k-means | nprobe 8 | 16 | 32 | 64 | 128 | Training |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SIFT | FAISS / siann | 0.716 / 0.718 | 0.840 / 0.839 | 0.925 / 0.924 | 0.973 / 0.974 | 0.993 / 0.993 | 13.0 / 1.3 s |
| GloVe | FAISS / siann | 0.631 / 0.631 | 0.712 / 0.712 | 0.780 / 0.780 | 0.839 / 0.839 | 0.890 / 0.889 | 12.8 / 1.3 s |
| Music-100 | FAISS / siann | 0.850 / **0.866** | 0.911 / **0.922** | 0.948 / **0.957** | 0.967 / **0.976** | 0.978 / **0.987** | 12.6 / 1.3 s |
| DBpedia, 100,000 (1,000 lists) | FAISS / siann | 0.847 / 0.850 | 0.902 / 0.904 | 0.943 / 0.945 | 0.969 / 0.972 | 0.987 / 0.988 | 2.0 / 0.7 s |

A second seed moves siann's recall by up to 0.004. Training takes a tenth of FAISS's time on a million
vectors, a third at 1,536 dimensions.

### Where a GPU call's time goes

*Reproduce with `gpu_small_batch.py`, `gpu_select_ab.py`.*

A query-major call for 100 queries has three stages: the coarse step (distances to the 4,000
centroids, then each query's nprobe nearest lists), the scan and the merge. SIFT, uint8 lists, nprobe
64, per call, each stage forced to finish before the next, so each includes a synchronization of about
0.175 ms (`gpu_small_batch_sift.txt`):

| Stage | Time per call |
| --- | ---: |
| Coarse distances (one fused multiply) | 0.224 ms |
| Choosing the lists: two-stage ordered selection, 32 threads per query | 1.015 ms |
| Choosing the lists: MLX's `argpartition` (unordered) | **0.301 ms** |
| Scan, 64 threads per query | 1.139 ms (202 GB/s) |
| Scan, 128 / 256 threads per query | 0.880 / 0.810 ms (261 / 284 GB/s) |
| Merge, as separate MLX operations over every thread's candidates | 0.272 ms |

- **Choose the probes by the scan and nprobe.** The query-major scan uses `argpartition` at every
  nprobe. For the list-major scan, the ordered selection is faster up to nprobe 16 (938,134 against
  581,377 queries per second at nprobe 8 on SIFT) and `argpartition` from 32 (317,163 against 199,095)
  (`gpu_select_ab_crossover.txt`).
- **128 threads per query** give the fastest whole call (91,774 queries per second at nprobe 64,
  against 73,913 for 64 threads and 88,992 for 256), and are no slower than 64 at any measured nprobe.
- **Merging inside the scan kernel** (each query's 128 threads in one threadgroup, their sorted best k
  merged pairwise in seven steps) is 0-5% faster than the separate merge and writes only k results per
  query (`gpu_merge_ab.txt`).

### What a new batch size costs

*Reproduce with `compile_cost.py`.*

With the batch size compiled into the GPU kernels, each new batch size compiles them again: 26-74 ms
(median) on top of a 1-4 ms search. Read at run time, as siann does, a new batch size costs 0-3 ms; a new
k still compiles once, 38-113 ms for an IVF. Warm searches run within 3% of each other either way (SIFT1M,
exact search and both IVF scans, both GPU backends). Random vectors, 100,000 x 128, nine batch sizes from 7
to 1,001 (`compile_cost_before.txt`: compiled in; `compile_cost_after.txt`: at run time).

### Work per query

*Reproduce with `dist_counts.py`.*

Small batches are limited by memory traffic, so the work is the number of vectors a query touches:
for the IVF, the centroids compared plus the vectors in the probed lists; for HNSW, FAISS's own count
(`hnsw_stats.ndis`). The IVF with 16,000 lists and the two-level coarse step (a quarter of 250 groups
probed), against HNSW (M = 32) at the nearest recall (`dist_counts_sift.txt`, `dist_counts_glove.txt`):

| Dataset, recall (IVF / HNSW) | IVF: distances, list KB | HNSW: distances, KB | HNSW touches fewer |
| --- | ---: | ---: | ---: |
| SIFT, 0.839 / 0.842 | 6,798, 301 | 764, 96 | 8.9x distances, 3.1x bytes |
| SIFT, 0.919 / 0.925 | 9,144, 595 | 1,184, 148 | 7.7x, 4.0x |
| SIFT, 0.967 / 0.974 | 13,736, 1,168 | 1,962, 245 | 7.0x, 4.8x |
| GloVe, 0.719 / 0.711 | 8,567, 1,085 | 1,568, 613 | 5.5x, 1.8x |
| GloVe, 0.832 / 0.856 | 15,948, 3,968 | 4,317, 1,686 | 3.7x, 2.4x |

Each of HNSW's visits costs more (scattered reads, each step depending on the last) than an IVF's
contiguous scan: on GloVe that cancels its 4-5x fewer vectors, on SIFT 7-9x fewer keep it ahead in small
batches below recall 0.99. Finer partitions cut the IVF's work (on SIFT at recall 0.97, 4,000 lists touch
21,934 vectors and 2,242 KB of lists), which pays on the GPU at high recall but not on the CPU (next).

### Where a small batch's time goes on the CPU

*Reproduce with `batch_profile.py`; the profile with `profile_batch.py` under `samply`, summed by
`samply_top.py`.*

SIFT, uint8 lists with the integer path, the Rust IVF in batches of 100, queries per second
(`batch_profile_sift.txt`, `batch_profile_sift_gprobe.txt`, `batch_profile_samply.txt`):

| | 4,000 lists, nprobe 64 | 16,000 lists, nprobe 128 |
| --- | ---: | ---: |
| One thread | 8,871 | 7,615 |
| 8 threads | 40,373 (4.6x) | 38,475 (5.0x) |
| 12 threads (the performance cores) | 40,626 | 40,683 |
| 16 threads | 38,974 | 37,789 |
| nprobe 1 (the coarse step and one list) | 289,401 | 149,314 |
| k = 1 / 10 / 100 | 38,970 / 38,974 / 37,334 | 37,701 / 37,789 / 36,114 |
| Exact coarse step instead of two-level | 37,818 | 27,315 |

- **The list scan is the cost:** about 84% of the search, the coarse step about 9% and the top-k updates
  about 6%.
- **Throughput stops growing at about 8 threads,** at about 40,000 queries per second; the efficiency
  cores neither help nor hurt.
- **With 4,000 lists the scan is bandwidth-bound:** float32 lists (four times the bytes) run 2.9x slower
  than uint8, and at the plateau the scan streams about 88 GB/s. 16,000 lists (about 63 vectors each)
  touch 1.6x fewer vectors at recall 0.97 and run at the same speed (37,878 against 38,798 queries per
  second; `fine_lists_sift.txt`): a fixed cost per list, not bandwidth, holds them back.
- **The centroids cost little:** they stay in cache, so varying the groups the two-level step probes
  (16,000 lists) changes the centroid bytes per query 11x (381 to 4,125 KB) and throughput only 1.4x.

## Approximate search: single queries

*Reproduce with `single_query.py --splits 1,4 --faiss`, `coarse_step.py`.*

Latency, median microseconds; HNSW on one thread, as it answers a single query
(`faiss_single_*_l2.txt`, `single_*_l2.txt`, `int_*_sift_l2.txt`):

| Dataset, recall (IVF / HNSW) | siann, one thread | siann, best split (storage, threads) | FAISS HNSW, float32 | FAISS HNSW, compressed |
| --- | ---: | ---: | ---: | ---: |
| SIFT, 0.83-0.85 / 0.842 | 42 (uint8, 8,000 lists, 8 groups; 0.851) | 64 (float32, 4; 0.828) | 53 | **29** |
| SIFT, 0.92 / 0.925 | 66 (uint8, 16 of 64 groups) | | 88 | **51** |
| SIFT, 0.972 / 0.974 | 147 (uint8) | **76** (uint8, 4) | 161 | 94 |
| SIFT, 0.994 / 0.992 | 244 (uint8) | **111** (uint8, 4) | 299 | 179 |
| GloVe, 0.712 / 0.716 | **58** (float32, 16 of 64 groups) | 60 (float32, 4) | 102 | 89 |
| GloVe, 0.83-0.84 / 0.852 | 173 (float32, 16 of 64 groups) | **111** (float32, 4) | 338 | 285 |
| GloVe, 0.894 / 0.894 | 338 (float32) | **174** (float32, 4) | 665 | 544 |

The one-thread rows marked with groups use the two-level coarse step, which `siann.Index` does not use
(it splits single queries over 4 threads, the column "best split").

- **Split over 4 threads, as siann answers a single query:** 1.5-3.1x compressed HNSW on GloVe; on SIFT
  0.45x at recall 0.83 and 1.2-1.6x from 0.97.
- **On one thread,** for many concurrent queries: with the exact coarse step, SIFT 0.64-0.73x compressed
  HNSW at recall 0.97-0.99 and GloVe 1.6x at 0.89; with the two-level step, GloVe 1.5-1.65x and SIFT
  0.69-0.77x at lower recall.
- **Splitting buys latency, not throughput:** a split query occupies 4 cores where HNSW uses one, so under
  many concurrent queries one query per thread is the fair comparison.
- **Four threads are best:** 1.3-2.0x one thread's latency for float32 (most at high nprobe); eight help
  only at nprobe 128 with compressed lists and are slower than one at low nprobe (72 against 66
  microseconds at nprobe 4).
- **On rayon's global pool** (all 16 cores), a split query pays about 100 microseconds to wake the pool's
  threads (nprobe 4: 103 against 66 on one thread); on a pool of 4 of its own, 45. FAISS's own split
  (`parallel_mode = 1`) has the same floor.

### The coarse step

*Reproduce with `coarse_step.py`.*

Comparing a query with every centroid is half of a single query at nprobe 16: single-query latency (Rust
IVF, float32 lists, one thread, SIFT L2) fitted against nprobe 1-16, the coarse step the intercept and a
list's cost the slope (`coarse_sift_l2.txt`):

| Lists | Coarse step | Per list | nprobe 16: recall, latency |
| ---: | ---: | ---: | ---: |
| 4,000 | **50 microseconds** | 2.7 | 0.828, 94 |
| 2,000 | 27 | 4.8 | 0.874, 104 |
| 1,000 | 16 | 8.8 | 0.924, 156 |

Fewer lists do not help: at matched recall, 1,000 lists (nprobe 8: 0.822 in 89 microseconds) are level
with 4,000 (nprobe 16: 0.828 in 94), and 4,000 win from recall 0.92.

**A two-level coarse step** compares a query with the centers of groups of centroids (64 for 4,000 lists),
then only with the centroids of its 16 nearest groups. 4,000 lists, uint8 on SIFT and float32 on GloVe,
median microseconds per call, exact coarse step against two-level (`coarse_step.py --nlists ""
--gprobes 8,16`; `coarse_two_level_routes_*.txt`):

| Dataset, nprobe: recall (exact / two-level) | One thread | Split over 4 threads | Batch of 8 |
| --- | ---: | ---: | ---: |
| SIFT, 16: 0.824 / 0.823 | 75 / 42 (1.79x) | 54 / 46 (1.17x) | 192 / 137 (1.40x) |
| SIFT, 32: 0.915 / 0.914 | 107 / 65 (1.65x) | 63 / 57 (1.11x) | 241 / 203 (1.19x) |
| SIFT, 48: 0.955 / 0.953 | 123 / 91 (1.35x) | 71 / 65 (1.09x) | 292 / 260 (1.12x) |
| GloVe, 16: 0.718 / 0.714 | 88 / 61 (1.44x) | 62 / 58 (1.07x) | 273 / 243 (1.12x) |
| GloVe, 64: 0.840 / 0.835 | 202 / 174 (1.16x) | 113 / 111 (1.02x) | 656 / 645 (1.02x) |
| GloVe, 128: 0.891 / 0.884 | 342 / 319 (1.07x) | 179 / 178 (1.01x) | 1,155 / 1,147 (1.01x) |

Probing 16 of 64 groups costs up to 0.007 in recall here; 8 groups up to 0.034. On the routed paths it
gains at most 1.17x for a single query and 1.40x for a batch of 8, least at high recall and on GloVe, so
`siann.Index` uses the exact coarse step.

**For a batch, through BLAS** (`coarse_blas.py`; `coarse_blas_4threads.txt`, `coarse_blas_16threads.txt`):
one matrix multiply of the queries against the centroids, ranked in Rust, finding the same lists
(identical neighbors on 1,000 queries of each dataset at batch sizes from 2 to 1,000,
`coarse_blas_check.txt`). Its speed over the Rust coarse step, on the first 200,000 vectors of each dataset
(1,789 lists, nprobe for recall 0.95: SIFT 40, GloVe 281, Music-100 30), median of 5 alternating rounds,
with every thread pool held to 4 threads and with all 16:

| Scan, threads | Batch 2 | 4 | 10 | 32 | 100 | 1,000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Query-major, 4 | 0.78-0.92 | 0.75-0.94 | 0.74-0.99 | 0.98-1.15 | 1.03-1.51 | 1.04-1.79 |
| Query-major, 16 | 0.55-0.78 | 0.61-0.88 | 0.47-0.84 | 0.58-0.98 | 0.74-1.00 | 1.02-1.13 |
| List-major, 4 | 0.89-1.50 | 0.95-1.30 | 1.10-1.52 | 1.33-1.63 | 1.14-1.23 | 1.17-1.24 |
| List-major, 16 | 0.90-1.59 | 0.88-1.34 | 1.06-1.70 | 1.39-2.04 | 1.22-1.47 | 1.03-1.16 |

The list-major scan gains from 10 queries (its losses at 2 and 4 are at sizes routing never sends it), so it
always takes the BLAS coarse step. For the query-major scan it depends on the cores: with 16, each query's
own coarse step is already spread over them; with 4 it pays from about 32 queries. So each index measures
it as a route (`cpu_blas_from`): with 4 threads it takes it from 32 queries on SIFT and Music-100, not on
GloVe, whose nprobe of 281 makes the coarse step a small share.

`siann.Index`, routed as it measured at build, against FAISS's IVF-Flat on the same lists at the same
nprobe, on the CPU, median of 3 alternating passes:

| Dataset, threads | Batch 1 | 2 | 4 | 10 | 32 | 100 | 1,000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SIFT, 4 | 1.67 | 1.19 | 1.40 | 1.48 | 2.13 | 2.62 | 2.69 |
| SIFT, 16 | 1.68 | 1.35 | 1.06 | 1.25 | 1.81 | 2.40 | 3.47 |
| GloVe, 4 | 2.28 | 1.10 | 1.09 | 1.15 | 1.17 | 1.18 | 1.17 |
| GloVe, 16 | 2.33 | 1.23 | 1.00 | 1.02 | 1.06 | 1.49 | 1.79 |
| Music-100, 4 | 0.85 | 0.90 | 0.88 | 0.95 | 1.11 | 1.64 | 2.16 |
| Music-100, 16 | 0.92 | 0.99 | 0.63 | 0.79 | 1.39 | 1.84 | 2.75 |

On Music-100 at nprobe 30 a query is cheap (FAISS answers single queries at about 31,000 per second), and
FAISS leads below 32 queries.

## List storage

*Reproduce with `fp16_lists.py --storages float32,float16,uint8 --faiss`, `single_query.py`,
`faiss_sq8_query.py`.*

Speed over float32 lists on the same path, L2, same run (`faiss_sq_sift_l2.txt`,
`faiss_sq_glove_l2.txt`):

| Path | float16, SIFT and GloVe, nprobe 16 / 64 | uint8, SIFT, nprobe 16 / 64 |
| --- | ---: | ---: |
| Rust, batches of 100 | 1.50-1.52x / 1.68-1.73x | **2.41x / 3.01x** |
| GPU, batches of 100 | 1.33-1.39x / 1.64-1.78x | **1.85x / 2.72x** |
| GPU, 10,000 (list-major) | 1.02-1.04x / 1.03-1.05x | 1.08x / 1.08x |
| Rust, 10,000 (list-major) | 0.89-0.90x / 0.85-0.89x | 0.96x / 0.98x |
| Rust, single queries (1 thread) | 0.65-0.68x / 0.54-0.57x | **1.23x / 1.55x** (the integer path) |

Smaller lists pay where the scan is memory-bound (batches of 100, split single queries) and cost where it
is not (one thread, unless byte lists take the integer path; the list-major scans). float16 moves recall
by at most 0.001 (exact on SIFT); uint8 is lossless for integer data.

**The integer path** (byte lists, integer queries), SIFT L2, single queries, median microseconds
(`int_single_sift_l2.txt`, `single_sift_l2_direct.txt`):

| | nprobe 16 | nprobe 64 | nprobe 128 |
| --- | ---: | ---: | ---: |
| uint8, float path, 1 thread | | 263 | 478 |
| **uint8, integer path, 1 thread** | **77** | **147** | **244** |
| uint8, integer path, 4 threads | 52 | 76 | 111 |
| FAISS IVF uint8, 1 thread | 62 | 136 | 249 |
| siann float32 lists, 1 thread | 103 | 237 | 405 |

The integer path is 1.8x the float path on one thread and level with FAISS's IVF. FAISS's uint8 lists
(`QT_8bit_direct`) round the query: with queries offset by 0.3 from integers, its distances equal the
rounded query's exactly (84,810, where the float query's is 84,802.08), so they are approximate for
non-integer queries; siann's integer path applies only to integer queries.

**FAISS's compressed indexes need dimensions in multiples of 8:** at 100 (GloVe) its float16 search is
2-6x slower than its own float32 (IVF single queries at nprobe 64: 786 against 4,452 per second; flat
float16 search on Gaussian data 0.118 s at 100 dimensions, 0.016 s at 104, float32 0.024 s at both).
Zero-padding to 104 leaves L2 distances unchanged, and the comparisons pad; padding costs FAISS's float32
IVF about 15% on GloVe, so for float32 the better of padded and unpadded is used.

## Approximate search through siann.Index

*Reproduce with `index_recall.py --dataset sift|glove|music100`, and with `--calibrate-on queries`.*

`siann.Index(xb, metric, recall=0.95)` on the full datasets, its recall measured on the datasets' own
queries (ties counted as found), and its speed at the batch sizes it routes (`index_recall_*.txt`):

| Dataset | Calibrated on | nprobe | Recall on the queries | Build | Queries/s: 1 / 100 / 10,000 |
| --- | --- | ---: | ---: | ---: | ---: |
| SIFT, L2 | its own vectors | 38 | 0.940 | 3.6 s | 12,836 / 109,967 / 262,376 |
| SIFT, L2 | 1,000 of the queries (recall on the other 9,000) | 46 | **0.955** | 3.6 s | 12,387 / 100,533 / 230,865 |
| GloVe, cosine | its own vectors | 360 | 0.946 | 6.5 s | 2,480 / 20,095 / 49,496 |
| Music-100, inner product | its own vectors | 129 | 0.986 | 3.9 s | 10,256 / 59,671 / 184,685 |
| Music-100, inner product | 1,000 of the queries (recall on the other 9,000) | 25 | **0.946** | 2.9 s | 18,011 / 167,574 / 433,851 |

- **Calibrate on queries like the real ones:** the index's own vectors miss the target either way (SIFT's
  queries are harder than its base vectors, Music-100's much easier); calibrated on 1,000 of the queries,
  the other 9,000 land within 0.005 of it.
- **The IVF is chosen on every dataset,** 2-11 times faster than exact search on the calibration sample.
- **The build takes 3-7 seconds for a million vectors:** k-means and the lists 1.6-1.9 s, routing 1.0-3.7 s.

### Routing approximate search

*Reproduce with `index_routing_ab.py --dataset sift|glove|music100`, with and without `--calibrate-on
queries`, and `ivf_routing.py`.*

Measured routing against fixed thresholds (single queries on the CPU, the GPU's query-major scan below
1,000 queries, its list-major scan from 1,000) on the same index: queries per second of the measured route
over the fixed one, where the two differ (`index_routing_ab_*.txt`).

| Dataset, calibrated on | 2-8 queries | 16-64 | 100-512 | 1,000-2,048 |
| --- | ---: | ---: | ---: | ---: |
| SIFT, its own vectors | 2.3-3.9x (CPU) | 1.4x at 16, 0.99x at 32 (CPU) | same | 1.15-1.3x (query-major) |
| SIFT, queries | 2.5-3.9x (CPU) | 1.6x at 16, 0.99x at 32 (CPU) | same | 1.1-1.2x (query-major) |
| GloVe, its own vectors | 1.6-3.7x | 1.2-1.3x (list-major) | 1.3-1.9x (list-major) | same |
| Music-100, its own vectors | 2.5-6.2x (CPU) | same | **0.77x at 512** (list-major) | same |
| Music-100, queries | 3.3-5.3x (CPU) | 1.1-2.0x (CPU) | same | 1.5-1.6x (query-major) |

- **Small batches gain most:** the GPU's fixed cost per call outweighs its speed below 8-64 queries,
  depending on nprobe, and the CPU answers them 1.1-6.2 times faster.
- **The crossovers move with nprobe** (`ivf_routing.txt`): at nprobe 46 on SIFT the CPU wins up to 16
  queries and the GPU's list-major scan beyond 1,024; at 370 on GloVe the GPU wins from 8 queries and its
  list-major scan at every size; at 25 on Music-100 the CPU wins up to 64 and the GPU's query-major scan up
  to 4,096.
- **The one loss comes from timing on the index's own vectors:** on Music-100 they made the list-major scan
  look faster at 512 queries, where on real queries it runs at 0.77 times the query-major scan. Timed on
  1,000 queries, the index takes no slower route at any batch size.
- **Timing the GPU first matters:** a GPU left idle by three CPU scans looked slower than it is at 100-128
  queries on Music-100 (0.74-0.90x), so at each batch size the index times the GPU's scans first
  ([DEVELOPMENT](DEVELOPMENT.md#rules-for-changing-the-code), "Timing").

## Changing an index

*Reproduce with `drift.py --dataset glove --base 200000`, `drift.py --dataset sift --base 1000000`,
`add_remove.py` and `grow.py`; `drift_*.txt`, `add_remove_sift.txt`, `grow_sift_200k.txt`.*

**Inserting into the lists against re-clustering** (`drift.py`): an IVF trained on part of a collection with
the rest inserted, against one re-clustered on the same contents, recall target 0.95 on the queries.
"Growth" trains on a random 10%; "new regions" clusters the collection into 50 regions and trains on all
but 10 of them (21% of GloVe's vectors, 24% of SIFT's are then inserted). Inserted / re-clustered:

| Dataset, split | Recall at the nprobe calibrated when trained | Queries in the new regions | nprobe for 0.95 | Largest list / mean | Speed at 0.95, batches of 1,000 |
| --- | --- | --- | --- | --- | ---: |
| GloVe 200,000, growth | 0.967 / 0.961 (0.950 when trained) | | 98 / 108 | 4.6 / 2.8 | 0.72x |
| GloVe 200,000, new regions | 0.957 / 0.960 | 0.936 / 0.955 | 273 / 255 | 6.1 / 3.4 | 0.78x |
| SIFT1M, growth | 0.972 / 0.972 (0.951) | | 23 / 23 | 5.5 / 4.0 | 0.93x |
| SIFT1M, new regions | 0.953 / 0.958 (0.951) | 0.957 / 0.964 | 43 / 40 | 23.6 / 5.9 | 0.51x |

- **Inserting keeps recall,** at the nprobe calibrated when trained; queries in regions the centroids never
  saw can fall below the target (GloVe, 0.936 against 0.955), hence recalibration after changes.
- **The cost is speed, through unbalanced lists:** on SIFT's new regions the largest list reached 23.6 times
  the mean, halving the speed; growth alone barely moves the balance (5.4 to 5.5 on SIFT).
- **Inserting is cheap and re-clustering fast:** siann assigns 2.2-3.4 million vectors per second to their
  lists, against 90,000-106,000 for FAISS's HNSW `add` (16 threads); re-clustering takes 0.13-0.42 s for
  200,000 vectors and 0.49-1.47 s for a million.
- **The speed column is from 3 calls per index** and varies by up to a third between runs; the large losses
  (SIFT's new regions) repeat.

**What changing an index costs** (`add_remove.py`): an IVF on 900,000 of SIFT1M's vectors (nprobe 48, recall
0.95 on the queries), queries per second:

| State | Batch 1 | 100 | 1,000 |
| --- | ---: | ---: | ---: |
| As built | 12,277 | 95,011 | 189,810 |
| 1,000 added, in the buffer | 10,039 | 70,977 | 150,434 |
| 10,000 added, in the buffer | 7,371 | 56,129 | 116,073 |
| Merged | 12,699 | 91,194 | 195,684 |
| 64 removed, masked | 11,340 | 85,155 | 186,299 |
| 512 removed, masked | 11,587 | 83,589 | 187,232 |
| Compacted | 11,880 | 87,888 | 188,734 |

With added vectors in the buffer, searches run at 0.59-0.82 times full speed; with removed vectors masked,
0.88-0.99, against a spread of 0.93-1.03 between runs (merged and compacted should match as built). The
buffer is searched on the CPU whatever the main search's device: for 1,000-10,000 vectors it is faster than
the GPU at nearly every batch size (`add_remove_sift.txt`, last table). A merge of 10,000 added vectors
takes 0.67 s, a compaction 0.68 s. Adding runs at 1.3 million vectors per second in one call and about 110
microseconds per call one at a time.

**Growing from empty** (`grow.py`): SIFT1M's first 200,000 vectors added 10,000 at a time to an empty index
(recall target 0.95, calibrated on 1,000 of the dataset's queries), against an index built from scratch on
the same vectors with the same target and queries, measured on 9,000 other queries:

| Index | Lists | nprobe | Recall@10 | Batch 1 | 100 | 1,000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Grown from empty | 1,600 | 33 | 0.952 | 20,818 | 167,303 | 351,075 |
| Built from scratch | 1,789 | 36 | 0.953 | 20,702 | 163,695 | 331,192 |

The grown index chose an IVF at its first merge, at 10,000 vectors, and re-clustered as it doubled, at
20,000, 40,000, 80,000 and 160,000 (1.0-1.6 s each); the other merges took 0.06-0.19 s. Adding all 200,000
took 7.8 s, against 1.6 s for building from scratch, for the same recall and speed.

## Memory

*Reproduce with `memory.py`, `memory.py --gpu torch` and `gpu_chunks.py`; `memory_sift.txt`,
`memory_sift_torch.txt`, `gpu_chunks.txt`, `gpu_chunks_budgets.txt`.*

**Peak memory of one search** (`memory.py`), MB, on SIFT1M (488 MB as float32), each case in a fresh
process after a warm-up: on the GPU, MLX's own peak allocation (its buffers do not show in the process's
resident memory); on the CPU, the resident memory's peak above where it started:

| Path | Batch 1 | 100 | 1,000 | 10,000 | 100,000 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Exact L2, GPU | 496 | 887 | 1,504 | 1,504 | 1,504 |
| Exact L1, GPU | 4 | 395 | 1,012 | 1,012 | 1,012 |
| IVF (recall 0.95), GPU | 0 | 9 | 92 | 1,569 | 3,923 |
| Exact L2, CPU | 4 | 26 | 22 | 36 | |
| Exact L1, CPU | 0 | 0 | 1 | 9 | |
| IVF, CPU | 0 | 0 | 1 | 8 | 90 |

Every path levels off as the batch grows, the GPU's IVF at the 4 GB budget per call. In one call, the IVF on
the GPU would take 15.7 GB at 100,000 queries, growing with the batch (a million queries would want about
157 GB), and on GloVe, at nprobe 364, 100,000 queries in one call overflow a 32-bit size inside MLX. After
the searches, MLX's cache held up to 4.4 GB, under its cap of 8 GB. A merge of 10,000 added vectors into the
million-vector IVF takes 1.4 GB more on the CPU path, and 2.1 GB plus 1.9 GB inside MLX on the GPU path:
copies of the vectors as the lists are rebuilt, which grow with the index.

On PyTorch's MPS backend (`gpu="torch"`), which reports no peak, the driver's allocation sampled during each
search rose by at most 1,429 MB (the IVF at 100,000 queries) and 1,008 MB for exact search, and stood at
2.5 GB at most afterwards, its cached buffers included: bounded, without a cap.

**Chunks against one call** (`gpu_chunks.py`): the IVF on SIFT1M (nprobe 46), queries per second and MLX's
peak MB, the neighbors identical in every case:

| Scan, batch | One call | Chunks within 4 GB |
| --- | ---: | ---: |
| Query-major, 1,000 | 198,108, 92 | 210,506, 92 |
| Query-major, 10,000 | 242,604, 924 | 242,862, 924 |
| Query-major, 100,000 | 237,959, 9,239 | 263,287, 2,310 |
| List-major, 1,000 | 177,292, 157 | 171,887, 93 |
| List-major, 10,000 | 252,837, 1,569 | 251,065, 1,569 |
| List-major, 100,000 | 166,861, 15,663 | 249,855, 3,923 |

Chunks within 4 GB run level with one call, and faster where one call's memory grows large; smaller budgets
cost the list-major scan 6% (2 GB) and 10% (1 GB) at 100,000 queries (`gpu_chunks_budgets.txt`), hence 4 GB.
GloVe's GPU timings varied by 20% or more between runs, too much to separate the budgets; its chunked
results were identical too.

## Threads

*Reproduce with `threads.py`; `threads_sift.txt`.*

One index searched from several threads at once, each searching in a loop, SIFT1M on the CPU, queries per
second:

| Index, batch | 1 thread | 4 threads |
| --- | ---: | ---: |
| Exact, 1 | 150 | 245 (1.63x) |
| Exact, 10 | 826 | 1,589 (1.92x) |
| IVF (recall 0.95), 1 | 11,814 | 20,371 (1.72x) |
| IVF, 10 | 27,575 | 48,502 (1.76x) |

Each search already spreads over several cores (a single query over 4 threads, a batch over all of them),
so more threads add less than their number.

## Against mlxvs on the GPU

*Reproduce with `mlxvs_compare.py --dataset sift|glove|music100`.*

mlxvs runs only on Apple GPUs, and is the GPU baseline: FAISS's Metal path is level with it in batches of
100 and slower at 10,000, with no graph index ("FAISS's Metal path on the GPU"). Queries per second, the
same data and queries (`mlxvs_*.txt`); mlxvs's CAGRA with graph degree 32 pruned from 64, as in its own
benchmarks, the faster of float32 and float16.

**Exact search:** siann's GPU kernels are 2.6-5.7x mlxvs's `brute_force_knn`.

| Dataset | Single: siann / mlxvs | Batches of 100 | Batch of 10,000 |
| --- | ---: | ---: | ---: |
| SIFT, L2 | 154 / 60 | 10,722 / 3,669 | 23,811 / 6,199 |
| GloVe, cosine | 162 / 54 | 10,139 / 3,153 | 20,396 / 5,341 |
| Music-100, inner product | 491 / 86 | 11,521 / 4,483 | 16,238 / 5,385 |

**IVF against IVF** (4,000 lists each, each library's own k-means; siann's lists uint8 on SIFT and
float16 on GloVe, mlxvs's IVF-Flat float32): recall within 0.006 of each other at the same nprobe, and
siann's GPU IVF 1.2-3.9x mlxvs's on single queries, 1.6-4.2x in batches of 100 and 1.7-2.4x in
batches of 10,000 on SIFT and GloVe. On Music-100 (siann's lists assigned by L2, float16;
`mlxvs_music100_ivf.txt`), mlxvs's IVF reaches a little more recall at the same nprobe, and at the
nearest recall siann's is 1.5-2.2x on single queries, 1.3-1.7x in batches of 100 and 1.2-1.3x in
batches of 10,000.

**mlxvs's CAGRA against siann's GPU IVF,** at the nearest recall (siann / CAGRA):

| Dataset, recall | Batches of 100 | Batch of 10,000 | CAGRA / siann |
| --- | ---: | ---: | ---: |
| SIFT, 0.925 / 0.932 | 123,922 / 182,460 | 311,030 / 805,121 | 1.5x, 2.6x |
| SIFT, 0.973 / 0.979 | 91,600 / 122,811 | 197,625 / 510,580 | 1.3x, 2.6x |
| SIFT, 0.993 / 0.994 | 63,257 / 77,252 | 117,203 / 246,364 | 1.2x, 2.1x |
| GloVe, 0.711 / 0.725 | 121,797 / 124,109 | 549,953 / 498,089 | 1.0x, 0.9x |
| GloVe, 0.890 / 0.882 | 37,456 / 42,228 | 118,631 / 108,056 | 1.1x, 0.9x |
| Music-100, 0.947 / 0.952 | 139,191 / 129,148 | 383,114 / 573,452 | 0.9x, 1.5x |
| Music-100, 0.977 / 0.976 | 69,098 / 78,246 | 191,041 / 277,303 | 1.1x, 1.45x |

- **CAGRA leads on SIFT in batches** (it also edges uint8 HNSW in batches of 100: 122,811 against 109,788
  at recall 0.98) **and on Music-100 at 10,000**; on GloVe the two are level, and CAGRA reaches at most
  recall 0.882 (itopk_size 256, the largest measured), where siann's IVF goes on with more probes.
- **Single queries belong to siann's CPU path:** mlxvs answers 1,380-1,970 per second on the GPU, siann's
  Rust IVF on one thread 4,453 on SIFT at recall 0.973 (6,254 with uint8 lists) and 5,057 on GloVe at 0.839.
- **L1 and L-infinity** are siann's alone.

## FAISS's Metal path on the GPU

*Reproduce with `faiss_metal.py --stage exact|ivf --dataset sift|glove|music100`, `--chunk` setting the
queries per call; `--stage tiny --metric l1|linf` for the metrics it refuses.*

FAISS 1.16's Mac builds run its flat and IVF indexes on the GPU through Metal (`index_cpu_to_gpu`), for L2
and inner product only. Its GPU memory is counted outside the process, about 4 GB per exact-search call of
1,000 queries against a million vectors, returned only when the process ends, so exact search runs in calls
of at most 1,000 queries (one of 10,000 would need over 40 GB, and froze this 64 GB machine); the IVF runs
in calls of up to 10,000.

**Exact search,** queries per second, FAISS's GPU and CPU (`faiss_metal_*_exact_*.txt`), against mlxvs and
siann's GPU ("Against mlxvs on the GPU"); FAISS's GPU returns exactly its CPU's neighbors in every run:

| Dataset | Batch | FAISS GPU | FAISS CPU | mlxvs | siann's GPU |
| --- | --- | ---: | ---: | ---: | ---: |
| SIFT, L2 | 100 | 3,963 | | 3,669 | 10,722 |
| SIFT, L2 | 10,000 (FAISS: calls of 1,000) | 4,222 | 2,789 | 6,199 | 23,811 |
| GloVe, cosine | 100 | 3,527 | 771 | 3,153 | 10,139 |
| GloVe, cosine | 10,000 (FAISS: calls of 900) | 3,387 | 2,070 | 5,341 | 20,396 |
| Music-100, inner product | 100 | 4,217 | 1,100 | 4,483 | 11,521 |
| Music-100, inner product | 10,000 (FAISS: calls of 1,000) | 4,392 | 4,607 | 5,385 | 16,238 |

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

- **mlxvs is the stronger GPU alternative.** FAISS's GPU is level with mlxvs for exact search in batches
  of 100 (0.94-1.12x) and 0.63-0.82x in batches of 10,000; its IVF is level with mlxvs's IVF-Flat in
  batches of 100 on SIFT (0.8-1.1x) and 0.35-0.51x in batches of 10,000. It has no graph index (FAISS's
  CAGRA runs only on CUDA).
- **FAISS's best approximate path on the Mac is its HNSW on the CPU:** at matched recall its GPU IVF is no
  faster in any case measured (batches of 10,000: SIFT 37,719 against compressed HNSW's 153,710; GloVe
  38,559 against 40,092; Music-100 153,723 against 291,948).
- **FAISS's GPU can return worse neighbors than its CPU.** On GloVe from nprobe 128 its GPU IVF finds
  fewer true neighbors than the same index on the CPU (0.880 against 0.891 at 128, 0.915 against 0.932 at
  256, in batches of 10,000); on SIFT and Music-100, and on GloVe below 128, the two agree within 0.001.
- **Single queries:** FAISS's GPU IVF answers 2,300-2,500 SIFT queries per second, 3.8-3.9x mlxvs's
  IVF-Flat and level with siann's GPU IVF, but its own CPU is faster still (4,280-11,351), as siann's is.

## High-dimensional text embeddings

*Reproduce with `mlxvs_compare.py --dataset dbpedia --base 100000 --queries 1000 --small 200 --nlist
1000` and `ivf_cpu.py --dataset dbpedia --metric l2 --base 100000 --queries 1000 --small 200 --nlist
1000 --no-torch`.*

DBpedia OpenAI embeddings (1,536 dimensions, cosine; [DATASETS](DATASETS.md)), the first 100,000 base
vectors, 1,000 queries and 1,000 lists. A graph's lead over an IVF usually grows with the collection, so
these give the direction for a million vectors, not the size of the gap (`mlxvs_dbpedia_100k.txt`,
`ivf_dbpedia_100k.txt`).

- **Exact search on the GPU:** siann's is 1.1-1.2x mlxvs's (26,744 against 21,912 queries per second in
  a batch of 1,000), against 2.6-5.7x at 100-128 dimensions: at 1,536 dimensions the matrix multiply,
  the same in both, is most of the time. It gives recall 1.0 faster than FAISS's HNSW gives any recall
  in a batch of 1,000 (HNSW: 22,932 at recall 0.915), and within 1.7x of CAGRA at recall 0.99.
- **mlxvs's CAGRA is 1.9-2.8x siann's GPU IVF** at the nearest recall, in batches of 100 and of 1,000:

  | Recall: siann / CAGRA | Batches of 100: siann / CAGRA | Batch of 1,000 |
  | --- | ---: | ---: |
  | 0.943 / 0.952 | 30,450 / 63,912 | 74,872 / 142,080 |
  | 0.969 / 0.976 | 16,831 / 38,855 | 41,151 / 81,354 |
  | 0.986 / 0.990 | 8,829 / 24,999 | 22,889 / 46,195 |

- **Against FAISS's HNSW on the CPU,** siann's GPU IVF (float16 lists) is 1.7-2.1x in batches of 100
  and 4.2-5.0x in batches of 1,000; on single queries HNSW is 2.4-2.7x siann's Rust IVF.
- **Against mlxvs's IVF-Flat,** siann's GPU IVF is 1.1-1.8x up to nprobe 32 (recall 0.94); from nprobe
  64, mlxvs's is 1.2-2.6x on single queries and in batches of 100, and the two are level in a batch of
  1,000.

### A graph built on the GPU, searched on the CPU

*Reproduce with `graph_faiss.py --dataset sift|glove|music100` and `graph_faiss.py --dataset dbpedia
--base 100000 --queries 1000`; the hnswlib comparison with `graph_cpu.py` (same options, plus
`--native`).*

A CAGRA graph built by mlxvs on the GPU (32 links per vector), loaded into a FAISS HNSW index as its only
layer, against FAISS's own HNSW (M = 32), both searched by FAISS's code. Single queries on one thread,
median microseconds at the nearest recall (`graph_faiss_*.txt`):

| Dataset | Build: GPU graph / FAISS HNSW | Single query: GPU graph / FAISS HNSW (recall) | GPU graph faster |
| --- | ---: | ---: | ---: |
| SIFT | 4.4 / 9.5 s | 73 / 86 (0.94); 130 / 152 (0.98); 236 / 285 (0.99) | 1.15-1.2x |
| GloVe | 6.5 / 14.6 s | 281 / about 290 (0.83-0.85); 520 / about 590 (0.88-0.89) | level to 1.2x |
| Music-100 (inner product) | 5.1 / 8.0 s | 53 / 60 (0.96); 94 / 112 (0.98) | 1.15-1.2x |
| DBpedia, 100,000 | 1.8 / 8.0 s | 172 / 185 (0.95); 281 / 315 (0.98); 485 / 542 (0.99) | 1.1x |

- **A graph built on the GPU searches as well as FAISS's HNSW, or a little faster,** and is built 1.6-4.4
  times faster than FAISS builds its HNSW on 16 threads. At the same 32 links per vector, FAISS's HNSW
  (M = 16) reaches far less recall.
- **hnswlib finds the same recall on the same graph, but searches slowly on Apple silicon** (its SIMD is
  for x86): 1.0-1.4 times FAISS's time at 100-128 dimensions, about 4 times at 1,536 (`graph_cpu_*.txt`).

## The graph index

siann's graph index ([IMPLEMENTATION](IMPLEMENTATION.md#graph-approximate-search)): CAGRA graphs of 32
links per vector, built by mlxvs or by siann's own builder, searched by siann's Rust code on the CPU and
through mlxvs on the GPU.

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
  threads per query, which 100 queries leave mostly idle on a 40-core GPU. Where mlxvs is installed, siann
  times both searches and routes each batch size to the faster.
- **What made it fast:** each lane computing its own candidate's whole distance, rather than the 32 lanes
  sharing each candidate's coordinates and summing across them, is 1.7-3.4 times faster
  (`metal_graph_sift_spread.txt`); a table of the computed vectors with 4 slots per kept candidate, in
  threadgroup memory, is 1.05-1.33 times faster than 2 slots, and 1.2-1.7 times faster than 16 at widths 64
  and 128 in batches of 10,000 (0.92 times at width 32): threadgroup memory per query sets how many queries
  share a GPU core (`metal_graph_sift_slots*.txt`).

### The graph through siann.Index

*Reproduce with `graph_index.py --dataset sift|music100|dbpedia` (on the Mac); on Linux,
`OPENBLAS_THREAD_TIMEOUT=4 cpu_graph.py --dataset sift|music100 --build-index`.*

`siann.Index(xb, metric, recall=0.95)` with its graph, calibrated on 1,000 of the dataset's queries and searched
on 9,000 others at its own routes, against FAISS's HNSW (M = 32, its faster variant: byte vectors on SIFT) at
the smallest efSearch that reaches siann's recall, and mlxvs's CAGRA at the smallest `itopk_size` that does;
queries per second on the M3 Max, each query searched once after a warm-up on others (`graph_index_sift.txt`,
`graph_index_music100.txt`, `graph_index_dbpedia.txt`):

| Dataset | Batch | siann's path | siann | FAISS HNSW | mlxvs CAGRA |
| --- | ---: | --- | ---: | ---: | ---: |
| SIFT1M | 1 | CPU graph | 20,064 | 15,244 | 1,801 |
| | 100 | CPU graph | 137,913 | 141,281 | 163,508 |
| | 9,000 | GPU graph | 694,355 | 215,998 | 838,626 |
| Music-100 | 1 | CPU IVF, split | 17,984 | 17,068 | 1,804 |
| | 100 | CPU graph | 114,813 | 124,013 | 123,994 |
| | 9,000 | GPU graph | 558,178 | 189,836 | 576,982 |
| DBpedia, 990,000 x 1,536 | 1 | GPU graph | 695 | 1,916 | 701 |
| | 100 | GPU graph | 24,692 | 6,251 | 38,598 |
| | 9,000 | GPU graph | 59,270 | 6,455 | 62,651 |

- **Large batches go to the graph on the GPU,** 2.9-9.2 times FAISS's HNSW, within 3-17% of mlxvs's CAGRA
  searching alone: siann's GPU path is mlxvs's search plus siann's own ranking of the results.
- **Small batches go to the CPU:** single queries 1.32 times FAISS's HNSW on SIFT (the graph) and 1.05 times
  on Music-100 (the IVF), batches of 100 within 2-7% of it (the graph). Single queries run 10-11 times as fast
  as mlxvs's GPU search, which pays a GPU call's fixed cost for each. Timing a few queries repeatedly keeps their rows in
  the caches and flatters HNSW about twice as much as siann, so each query here is searched once
  (`single_query_gap.py`, `single_query_gap_sift.txt`, `single_query_gap_music100.txt`).
- **At batches of 100, mlxvs's CAGRA on the GPU is 1.08-1.19 times siann's CPU graph,** which routing chose
  there: siann's own GPU path, the same CAGRA search, would probably have been faster, so the build's timing put the
  CPU-GPU crossover too high at that size on these runs.
- **At 1,536 dimensions** the graph on the GPU leads FAISS 3.9-9.2 times from 100 queries; single queries
  run at 0.36 times FAISS's HNSW, routed to the GPU as mlxvs's run.
- **Building:** siann's index with its graph took 12.6 s (SIFT1M), 11.8 s (Music-100) and 85.2 s (DBpedia),
  against FAISS's HNSW in 5.6, 8.7 and 96.5 s.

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

## Inner product

*Reproduce with `backends.py --dataset glove-raw|music100 --metrics ip`, `blas_l2.py --metric ip`,
`ip_lists.py`, `ivf_cpu.py --metric ip`, `ip_reduction.py`.*

Two datasets with vectors of uneven length: Music-100, made to be compared by inner product (lengths
0.017 to 2.12, the longest 2.9 times the median), and raw GloVe-100, word vectors with their lengths
kept (0.04 to 18.7, 3.4 times the median) ([DATASETS](DATASETS.md)).

**Exact search** against FAISS's `IndexFlatIP` (`ip_exact_*.txt`, `ip_blas_*.txt`):

| Queries | Music-100: GPU | Music-100: CPU (BLAS) | Raw GloVe: GPU | Raw GloVe: CPU (BLAS) |
| ---: | ---: | ---: | ---: | ---: |
| 100 | **16.9x** (0.007 against 0.115 s) | **2.71x** | **17.7x** (0.008 against 0.136 s) | **2.70x** |
| 1,000 | **6.3x** (0.039 against 0.247 s) | 0.90x | **5.9x** (0.049 against 0.287 s) | 0.94x |
| 10,000 | **4.3x** (0.388 against 1.666 s) | | **4.1x** (0.482 against 1.985 s) | |

**The IVF's lists are assigned by L2 and probed by inner product.** Assigned by inner product, as FAISS's
inner-product IVF assigns them, centroids pointing towards long vectors attract much of the data. GPU IVF,
the same centroids, float16 lists (`ip_lists_*.txt`):

| Dataset, lists assigned by | Largest list | 10 largest hold | Empty | Recall, nprobe 16 / 128 | 10,000 queries/s, nprobe 16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Music-100, inner product | 20,645 | 10% | 22% | 0.887 / 0.979 | 77,575 |
| Music-100, **L2** | 1,402 | 1% | none | **0.911** / 0.977 | **652,963** |
| Raw GloVe, inner product | 35,725 | 21% | 39% | 0.373 / 0.641 | 17,117 |
| Raw GloVe, **L2** | 2,066 | 2% | none | 0.210 / 0.443 | **876,751** |

At matched recall the L2-assigned lists are faster on both: on Music-100 1.7-2.6x in batches of 100 and
4.1-8.4x at 10,000; on raw GloVe, though they need more probes (nprobe 512 for recall 0.727, against 256),
2.6x and 7.6x at 0.73, 1.8x and 4.6x at 0.85-0.87 (`ip_lists_glove-raw_wide.txt`). Probing by L2 as well
fails (recall at most 0.40).

**On Music-100, the IVF against FAISS's HNSW** (M = 32) with inner product, at the nearest recall; queries
per second, siann's fastest path for each batch (`ip_ivf_music100.txt`):

| Recall: IVF / HNSW | Single, one thread: Rust IVF / HNSW | Batches of 100: siann / HNSW | 10,000: GPU IVF / HNSW |
| --- | ---: | ---: | ---: |
| 0.911 / 0.924 | 22,130 / 26,121 | 173,743 (Rust) / 181,860 | 638,213 / 291,948 |
| 0.948 / 0.956 | 18,368 / 13,057 | 127,096 (GPU) / 121,176 | 383,269 / 170,000 |
| 0.978 / 0.976 | 7,645 / 8,288 | 54,784 (GPU) / 70,719 | 194,597 / 93,038 |

siann's IVF is level with HNSW on single queries (on one thread) and in batches of 100 (0.8-1.4x), and
2.1-2.3x HNSW in batches of 10,000. FAISS's own IVF, with its inner-product lists, is 2.3-34x slower than
siann's. Exact search on the GPU gives recall 1.0 at 25,773 queries per second in batches of 10,000.

**On raw GloVe no IVF works well:** siann's reaches recall 0.443 by nprobe 128 and FAISS's 0.641
(`ip_ivf_glove-raw.txt`). FAISS's HNSW with inner product reaches 0.888 at 14,126 queries per second in
batches of 100 and 15,294 in batches of 10,000 (efSearch 256); exact search on the GPU gives recall 1.0
at about 12,500 in batches of 100 (0.88x HNSW) and about 20,700 in batches of 10,000 (1.35x).

**Reduced to L2** (each base vector extended by sqrt(M^2 - |x|^2) to the longest length M, each query by
0), the lists balance but recall falls, for the IVF and FAISS's HNSW alike: on Music-100 0.24-0.81 and
0.58-0.79 (against 0.88-0.99 with inner product), on raw GloVe 0.03-0.34 and 0.16-0.34, as the added
coordinate dominates the distances.

## PyTorch against MLX

*Reproduce with `torch_select_ab.py --dataset sift|glove`, and `index_recall.py ... --gpu torch` for
siann.Index.*

The same Metal code through `torch.mps.compile_shader`, on the same lists (float32, the same centroids):
the same neighbors as MLX's IVF, index for index. L2, queries per second, PyTorch / MLX
(`torch_select_ab_*.txt`):

| Dataset | nprobe | Recall | Single | Batches of 100 | Batch of 10,000 |
| --- | ---: | ---: | ---: | ---: | ---: |
| SIFT | 8 | 0.716 | 1,655 / 2,572 | 100,110 / 118,950 | 871,159 / 879,927 |
| SIFT | 16 | 0.840 | 1,446 / 2,070 | 75,656 / 86,824 | 521,842 / 525,111 |
| SIFT | 32 | 0.925 | 1,121 / 1,468 | 52,877 / 58,333 | 313,611 / 295,787 |
| SIFT | 64 | 0.973 | 805 / 968 | 32,852 / 34,921 | 194,432 / 182,272 |
| SIFT | 128 | 0.993 | 541 / 614 | 19,121 / 19,803 | 108,639 / 107,322 |
| GloVe | 8 | 0.631 | 1,639 / 2,513 | 99,963 / 113,876 | 899,436 / 889,301 |
| GloVe | 16 | 0.712 | 1,450 / 1,992 | 80,595 / 91,142 | 532,096 / 530,652 |
| GloVe | 32 | 0.780 | 699 / 1,395 | 57,325 / 63,073 | 339,220 / 303,899 |
| GloVe | 64 | 0.839 | 817 / 945 | 36,660 / 39,236 | 206,804 / 194,198 |
| GloVe | 128 | 0.890 | 422 / 602 | 21,199 / 22,571 | 113,667 / 114,019 |

On batches of 10,000 the two run level up to nprobe 16, and PyTorch is up to 1.12x MLX above it. On
batches of 100 PyTorch reaches 0.84-0.97x MLX's speed, and on single queries 0.50-0.88x, from its fixed
cost of about 0.2 ms per call.

**Through siann.Index** (`gpu="torch"` against `gpu="mlx"`, recall target 0.95; `index_recall_*_torch.txt`):
the same neighbors on the same lists, and recall within 0.003 with each building its own. Queries per second,
PyTorch / MLX (single queries go to the CPU on both):

| Dataset, calibrated on | Recall | Build | Single | 10 | 100 | 1,000 | 10,000 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| SIFT, queries | 0.955 / 0.955 | 5.8 / 3.6 s | 12,300 / 12,387 | 35,293 / 35,543 | 80,762 / 100,533 | 190,547 / 178,898 | 201,684 / 230,865 |
| GloVe, its own vectors | 0.947 / 0.946 | 11.2 / 6.5 s | 2,379 / 2,480 | 3,206 / 3,846 | 17,352 / 20,095 | 37,664 / 41,929 | 40,524 / 49,496 |
| Music-100, queries | 0.949 / 0.946 | 5.2 / 2.9 s | 17,450 / 18,011 | 64,427 / 65,352 | 131,788 / 167,574 | 396,229 / 402,705 | 428,628 / 433,851 |

PyTorch runs at 0.79-0.86 times MLX's speed in batches of 100, 0.90-1.07 at 1,000 and 0.82-0.99 at 10,000.
Building takes longer: its k-means is slower, and its routes are measured twice
([BACKENDS](BACKENDS.md#pytorch-mps)).

## Exact search on NVIDIA GPUs

*Reproduce with `benchmarks/colab/nvidia_exact.ipynb` (Kaggle or Colab, a T4; `nvidia_exact.py`, which it
embeds).*

`siann.Index(xb, metric, gpu="torch")` on CUDA, pinned to the GPU, against FAISS 1.14's GPU brute force
(`GpuIndexFlat`, the base kept on the GPU), on 200,000 Gaussian vectors of 128 dimensions, k = 10, on a Tesla
T4 (Kaggle); queries per second, distinct queries in each call (`nvidia_exact_t4_tiles.txt`):

| Metric | siann, 100 | FAISS, 100 | Ratio | siann, 1,000 | FAISS, 1,000 | Ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| L2 | 20,139 | 31,270 | 0.64x | 47,953 | 45,640 | **1.05x** |
| Inner product | 26,022 | 34,730 | 0.75x | 43,698 | 47,750 | 0.92x |
| Cosine | 25,483 | 35,098 | 0.73x | 42,979 | 48,878 | 0.88x |
| L1 | 9,743 | 8,577 | **1.14x** | 15,074 | 10,673 | **1.41x** |
| L-infinity | 9,488 | 8,492 | **1.12x** | 14,776 | 10,607 | **1.39x** |

- **The same neighbors:** siann's GPU results equal its CPU's on every metric, and hold every one of FAISS's.
- **L1 and L-infinity lead,** through siann's Triton kernel, which computes a tile of distances and keeps
  each query's best k in registers, so no distance matrix is written; FAISS has no matrix-multiply form for
  them either.
- **L2, inner product and cosine** are cuBLAS's matrix multiply (`torch.matmul`), as FAISS's are, then siann's
  Triton selection. At 1,000 queries per call `Index.search` takes 20.0 ms: the product 15.2 ms, the
  selection 6.1 ms. In batches of 100 the same run's timing of one repeated call puts L2 at 3.2 ms per
  batch, near FAISS's 3.2 ms, so the 0.64-0.75x there carries a wide spread.
- **Where L2's time goes,** milliseconds per batch, the GPU synchronized:

| Batch | The product q.x | torch.addmm (with the norms) | torch.topk over the matrix | siann's selection | Index.search |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 1.27 | 1.77 | 2.42 | 1.53 | 3.20 |
| 1,000 | 15.22 | 21.88 | 24.08 | 6.07 | 20.04 |

  The choices that follow from it are in [BACKENDS](BACKENDS.md#pytorch-cuda).

## The IVF on NVIDIA GPUs

*Reproduce with `benchmarks/colab/nvidia_ivf.ipynb` (Kaggle or Colab, a T4; `nvidia_ivf.py` and
`nvidia_graph.py`, which it embeds).*

siann's IVF on a Tesla T4 (Kaggle), on the lists `siann.Index(xb, "l2", gpu="torch", recall=target,
kind="ivf", calibration_queries=...)` builds over SIFT's first 200,000 vectors (1,789 lists, stored as bytes),
nprobe calibrated on 1,000 of SIFT's queries and recall tested on the other 9,000; k = 10, queries per second,
distinct queries in each call (`nvidia_ivf_t4.txt`). Two scans of the same lists: siann's Triton kernel (what
siann runs), and PyTorch's built-in operations, each query's probed lists gathered into one block. FAISS 1.14's
GPU IVF has as many lists and the smallest nprobe reaching siann's recall. Both scans return the CPU IVF's
neighbors on every metric (checked on the T4).

| Search | Recall | Batches of 100 | Batches of 1,000 |
| --- | ---: | ---: | ---: |
| siann's IVF on the GPU, Triton scan, nprobe 36 | 0.953 | **121,958** | **264,409** |
| The same lists, PyTorch's built-in operations | 0.953 | 4,286 | 4,360 |
| siann's IVF on the CPU, nprobe 36 | 0.953 | 17,882 | 20,022 |
| FAISS's GPU IVF, nprobe 36 | 0.954 | 84,889 | 94,938 |
| siann's IVF on the GPU, Triton scan, nprobe 84 | 0.990 | **87,963** | **133,524** |
| The same lists, PyTorch's built-in operations | 0.990 | 1,864 | 1,874 |
| siann's IVF on the CPU, nprobe 84 | 0.990 | 9,357 | 10,407 |
| FAISS's GPU IVF, nprobe 82 | 0.990 | 40,715 | 42,941 |

- **Against FAISS's GPU IVF,** at the same recall: 1.44x and 2.79x at 0.95, 2.16x and 3.11x at 0.99, in batches
  of 100 and 1,000.
- **The Triton scan is 28-71x the built-in operations,** which gather each query's probed lists, padded to the
  longest, into one tensor before computing a distance.
- **Against the graph** on the same GPU ([Graphs on NVIDIA GPUs](#graphs-on-nvidia-gpus)): the IVF leads at
  0.95 (264,409 against 183,125 in batches of 1,000) and the two are level at 0.99; `siann.Index` times both and
  routes each batch size to the faster.
- **The graph build's step,** each vector's 64 nearest (k = 65, nprobe 16): 218,188 vectors per second through
  the Triton scan against 20,598 by exact search on the GPU, 0.9 s against 9.7 s for all 200,000; the IVF's
  rough graph holds 0.793 of the true 64 nearest, which the pruning makes up for ("Building graphs").

## Graphs on NVIDIA GPUs

*Reproduce with `benchmarks/colab/nvidia_graph.ipynb` (Kaggle or Colab, a T4; `nvidia_graph.py`, which it
embeds).*

`siann.Index(xb, "l2", gpu="torch", recall=target, kind="graph", calibration_queries=...)` on a Tesla T4
(Kaggle), SIFT's first 200,000 vectors, calibrated on 1,000 of SIFT's queries and tested on the other 9,000;
each device pinned (`device="gpu"`, `device="cpu"`), k = 10, queries per second, distinct queries in each call
(`nvidia_graph_t4.txt`). FAISS 1.14's GPU IVF has as many lists (1,789) and the smallest nprobe reaching the
recall siann's GPU search reached; its GPU CAGRA (`GpuIndexCagra`), in FAISS's builds with cuVS, was not
measured.

| Search | Recall | Batches of 100 | Batches of 1,000 |
| --- | ---: | ---: | ---: |
| siann's graph on the GPU, target 0.95 (width 27) | 0.951 | **111,238** | **183,125** |
| siann's graph on the CPU, target 0.95 (ef 27) | 0.951 | 34,261 | 38,714 |
| FAISS's GPU IVF, nprobe 35 | 0.952 | 86,235 | 96,883 |
| siann's graph on the GPU, target 0.99 (width 63) | 0.990 | **79,019** | **127,359** |
| siann's graph on the CPU, target 0.99 (ef 64) | 0.990 | 19,094 | 20,353 |
| FAISS's GPU IVF, nprobe 81 | 0.990 | 40,829 | 43,207 |
| siann's exact search on the GPU | 1.000 | 28,971 | 49,309 |
| FAISS's GPU brute force (`GpuIndexFlatL2`) | 1.000 | 34,758 | 48,185 |

- **Against FAISS's GPU IVF,** at the same recall: 1.29x and 1.89x at 0.95, 1.94x and 2.95x at 0.99, in batches
  of 100 and 1,000. The graph's lead grows with recall, as the IVF's work does faster than the graph's.
- **The target holds:** calibrated on 1,000 queries, the GPU and the CPU searches each reached 0.951 and 0.990
  on the 9,000 others.
- **Against exact search** on the same GPU: 2.6-3.8x.
- **The build,** in 17-19 s: the IVF (siann's k-means on the GPU), the graph (9.2-9.5 s: each vector's 64
  nearest by exact search on the GPU in this run, then CAGRA's pruning in Rust on the CPU; siann finds them
  through its IVF on the GPU, 0.9 s against exact search's 9.7 s for that step, "The IVF on NVIDIA GPUs"), both
  search widths calibrated, and routing timed (under 2 s). Routing sent batches below 5-9 queries to the graph
  on the CPU and larger ones to the GPU.

## cuVS as a plug-in on NVIDIA GPUs

*Reproduce with `benchmarks/colab/nvidia_cuvs.ipynb` (Kaggle or Colab, a T4; `nvidia_cuvs.py` and
`nvidia_graph.py`, which it embeds).*

`siann.Index(xb, "l2", gpu="torch", recall=target, kind="graph", calibration_queries=...)` on a Tesla T4
(Kaggle) with cuVS 26.06, SIFT's first 200,000 vectors, calibrated on 1,000 of SIFT's queries and tested on the
other 9,000: the graph built by cuVS (`graph_builder="auto"`, cuVS installed) or by siann
(`graph_builder="siann"`), each searched by siann's Triton search and by cuVS's (its `single_cta` algorithm, as
siann calls it), each search pinned and calibrated to the target on its own; k = 10, queries per second, distinct
queries in each call (`nvidia_cuvs_t4.txt`).

| Target | Graph (built in) | Search, width | Recall | Batches of 100 | Batches of 1,000 |
| --- | --- | --- | ---: | ---: | ---: |
| 0.95 | cuVS's (4.3 s) | siann's Triton, 30 | 0.951 | **170,085** | **308,056** |
| | | cuVS's, 30 | 0.950 | 71,341 | 297,147 |
| | siann's (4.8 s) | siann's Triton, 27 | 0.951 | **177,975** | 311,404 |
| | | cuVS's, 27 | 0.950 | 73,207 | **313,473** |
| 0.99 | cuVS's (0.9 s) | siann's Triton, 71 | 0.990 | **84,093** | 119,389 |
| | | cuVS's, 71 | 0.991 | 52,846 | **143,124** |
| | siann's (4.3 s) | siann's Triton, 63 | 0.990 | **95,019** | 140,736 |
| | | cuVS's, 63 | 0.990 | 59,036 | **179,618** |

- **In batches of 100 siann's search leads, 1.6-2.4 times;** in batches of 1,000 the two are level at 0.95
  and cuVS's leads 1.20-1.28 times at 0.99. With cuVS installed, siann times both and routes each batch size to
  the faster: here the largest batches (from 2,048 or 4,096 queries) to cuVS's search.
- **siann's graph needs a narrower search for the same recall** (27 against 30, 63 against 71), so both searches
  run as fast or faster on it; the fastest at 0.99 in batches of 1,000 is cuVS's search on siann's graph.
- **Builds:** siann's graph in 4.3-4.8 s (each vector's 64 nearest through siann's IVF on the GPU), cuVS's in
  4.3 s, then 0.9 s in the same process.
- **cuVS's other search algorithms** at the same widths: `multi_cta` 0.68-0.92 times `single_cta`'s speed;
  `auto` the same as `single_cta`. siann pins `single_cta`, since `auto` chooses by batch size and a width
  calibrated through it did not hold at another batch size.
- **The targets hold** for every search on both graphs, and cuVS searches siann's graphs, given to it through
  `cagra.from_graph`, for L2, inner product and cosine (the check at the start of the run).

## On Linux

*Reproduce with the `x86_bench.yml` workflow (Actions, CPU benchmark on Linux, Run workflow), which runs
`x86_cpu.py` on GitHub's Linux runners; raw output in `results/x86_cpu_linux_*.txt`.*

siann's CPU path against FAISS on GitHub's Linux runners, 4 threads each: an AMD EPYC 7763 (x86-64) and an
unnamed ARM processor. The data are synthetic, as the datasets are too large for a runner: 200,000 vectors
of 128 dimensions from 100 clusters in 16 dimensions, projected so that an IVF at recall 0.95 probes 9 of
1,789 lists, as on SIFT, and 1,000 queries from the same clusters; siann's exact neighbors are FAISS's in
every case, and `OPENBLAS_THREAD_TIMEOUT` is 4 (below). Each figure is one pass on a shared machine: L1,
which makes no BLAS calls, varies 0.86-1.32x between two passes, so read differences of that size as noise.

Exact search, siann's queries per second as a multiple of FAISS's flat index, by batch size:

| Metric | x86-64: 1 | 10 | 100 | 1,000 | ARM: 1 | 10 | 100 | 1,000 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L2 | 3.69 | 1.67 | 1.13 | 1.07 | 3.30 | 1.59 | 1.27 | 1.18 |
| inner product | 2.91 | 1.33 | 0.96 | 0.91 | 2.46 | 1.24 | 1.03 | 0.97 |
| L1 | 1.87 | 2.17 | 2.53 | 2.67 | 1.93 | 1.94 | 1.65 | 2.07 |
| L-infinity | 20 | 29 | 30 | 34 | 15 | 17 | 14 | 18 |

Approximate search by L2, through siann's IVF: `siann.Index(recall=0.95, kind="ivf")` calibrated on 1,000
separate queries reaches recall 0.961 at nprobe 9. (With its graph, on real datasets, see [The graph through
siann.Index](#the-graph-through-siannindex).) FAISS's IVF-Flat, on the same number of lists, reaches 0.972 at nprobe 10, and its HNSW
(M 32) 0.968 at efSearch 12, the first settings at or above siann's recall. siann's queries per second as a
multiple of each:

| Against | x86-64: 1 | 10 | 100 | 1,000 | ARM: 1 | 10 | 100 | 1,000 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IVF-Flat | 3.57 | 0.94 | 0.92 | 1.24 | 5.42 | 0.81 | 0.62 | 1.05 |
| FAISS HNSW | 0.39 | 0.47 | 0.75 | 1.08 | 0.59 | 0.36 | 0.40 | 0.75 |

On these 4-thread machines siann's IVF leads FAISS's on single queries and at 1,000 queries and trails it
at 10 and 100 (0.62-0.94); on the M3 Max it leads at every batch size on SIFT and GloVe ([The coarse
step](#the-coarse-step)). These vectors suit a graph more than SIFT does: HNSW leads siann's IVF up to 2.8x
below 1,000 queries.

**NumPy's OpenBLAS.** These runs multiplied through NumPy's BLAS, on Linux OpenBLAS, whose threads spin after each call, slowing the
Rust code that follows on the same cores. With `OPENBLAS_THREAD_TIMEOUT=4` they sleep at once; siann's
queries per second with it, as a multiple of OpenBLAS's default (28), the same build on the same runner:

| Search | x86-64: 1 | 10 | 100 | 1,000 | ARM: 1 | 10 | 100 | 1,000 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Exact L2 | 0.93 | 1.22 | 1.47 | 1.49 | 0.83 | 1.16 | 1.33 | 1.33 |
| Exact L1 | 1.00 | 0.86 | 1.00 | 0.99 | 1.32 | 0.97 | 0.99 | 1.00 |
| IVF, L2 | 1.02 | 1.03 | 1.37 | 2.00 | 1.01 | 1.07 | 1.01 | 1.73 |

L1 makes no BLAS calls, so its row shows the passes' spread. With the short timeout the IVF's routing took
the BLAS coarse step from 32 queries on x86-64 and, in this pass, from 128 on ARM, hence ARM's flat batch of
100.

**x86-64-v3.** The x86-64 wheels are compiled for x86-64-v3 (AVX2 and FMA). Built for any x86-64 processor
instead (`x86_cpu_linux_x86_64_baseline.txt`), siann runs L1 1.46-1.75x and L-infinity 1.85-2.04x slower
on this runner, and 1.9-2.4x slower on an Intel Xeon 6975P-C runner (`x86_cpu_linux_xeon_*.txt`), where
single L1 queries fall to 0.65x FAISS's speed. L2 and inner product do not change, as NumPy's BLAS does
their arithmetic.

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
