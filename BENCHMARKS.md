# Benchmarks

*Part of the [siann documentation](README.md#documentation).*

siann against [FAISS](https://github.com/facebookresearch/faiss) (Meta's similarity-search library), the
strongest option for each case, on a Mac, on an NVIDIA GPU and on Linux CPUs: exact search returning FAISS's
neighbors, approximate search at matched recall. The [README](README.md#how-it-compares) sums the results up;
this page has the measurements behind them, each with the script that reproduces it (in
[benchmarks/](benchmarks/), raw output in [benchmarks/results/](benchmarks/results/)).
[IMPLEMENTATION](IMPLEMENTATION.md) explains where the speed comes from; siann's own measurements, such as how
well calibration holds or how fast a graph grows, are with the features they describe ([TUNING](TUNING.md),
[IMPLEMENTATION](IMPLEMENTATION.md), [PLUGINS](PLUGINS.md)).

## Key findings

- **Approximate search on a Mac:** siann leads FAISS's HNSW in 22 of 24 cases, 1.1-7.6 times, at the same or
  higher recall; large batches go to the GPU, 2.0-7.6 times. FAISS leads in two, by at most 9%
  ([Approximate search on a Mac](#approximate-search-on-a-mac)).
- **Exact search on a Mac:** siann leads from 100 queries, 2.3-5.4 times for L2, cosine and inner product; for L1
  and L-infinity, which FAISS has no fast path for, 1.8-39 times at every batch size. FAISS's GPU leads on single L2
  queries (0.85 times) ([Exact search on a Mac](#exact-search-on-a-mac)).
- **On an NVIDIA GPU (a T4):** siann's IVF and graph lead FAISS's GPU IVF 1.3-3.1 times in batches, and siann's
  CPU graph leads it on single queries; in exact search FAISS leads for L2, cosine and inner product up to batches
  of 100, siann from 1,000 and for L1 and L-infinity throughout ([On NVIDIA GPUs](#on-nvidia-gpus)).
- **On 4 Linux CPUs:** siann's exact search leads at small batches and for L1 and L-infinity; for approximate
  search FAISS's HNSW leads siann's IVF, and siann's graph and FAISS's HNSW trade places by dataset and batch size
  ([On Linux](#on-linux)).
- **The speed is siann's own code, not the framework it runs on:** written with MLX's or PyTorch's built-in
  operations, every GPU backend is slower than FAISS on the CPU ([IMPLEMENTATION](IMPLEMENTATION.md#each-path-is-fast)).

## Setup

| Platform | Measured on | What it can and cannot show |
| --- | --- | --- |
| macOS, Apple silicon | a dedicated Apple M3 Max (16 CPU cores, 40-core GPU, 64 GB), quiet during each run | every Mac number; other Apple chips are not measured |
| NVIDIA GPUs | a Tesla T4 rented on Kaggle, in runs of about 5 minutes | one older, smaller GPU, and collections of 200,000 vectors |
| Linux | GitHub's shared 4-CPU runners (an AMD EPYC 7763 and an ARM processor), and a 4-CPU Docker container on the M3 Max | how siann compares on a small machine; noisy (passes differ by up to about 30%), and nothing about large servers |
| Windows | not benchmarked (tested on every commit) | |

- **Data:** SIFT1M (L2), GloVe-100 (cosine), Music-100 (inner product), DBpedia OpenAI 1M (cosine, 1,536
  dimensions) and Gaussian vectors ([DATASETS](DATASETS.md)); k = 10 throughout.
- **Recall** at 10 counts a returned neighbor as correct when it is no farther than the exact 10th nearest, so that
  ties broken differently (common on SIFT's integer data) are not misses.
- **Timing:** each path pinned (`search(path=...)`), each query searched once, after a warm-up on others; repeating
  a few queries keeps their rows in the caches and flatters HNSW about twice as much as siann
  (`single_query_gap.py`). Repeated runs differ by up to 15% on the Mac, so smaller differences there are noise.
- **siann's optional plug-ins** (cuVS, mlxvs) are not used: siann's own builder and search throughout. With
  and without them: [PLUGINS](PLUGINS.md).

### FAISS at its best

Every comparison uses FAISS's strongest option for the case, set up as it is fastest:

- **On the CPU:** its flat index for exact search; for approximate search HNSW (M 32), its strongest CPU method,
  plain and compressed (bytes, `QT_8bit_direct`, on SIFT; float16 elsewhere), whichever is faster, at the smallest
  efSearch reaching siann's recall. Compression speeds its HNSW up 1.6-2.3 times on SIFT.
- **Settings it needs:** `faiss.cvar.distance_compute_blas_threshold = 20` for exact L2 below 128 dimensions
  (FAISS 1.16's default skips BLAS below 128,000 queries and runs 4-7 times slower), and dimensions padded to a
  multiple of 8 for its compressed indexes (at GloVe's 100, float16 search is 6.5 times slower than at 104).
- **On a Mac's GPU:** FAISS 1.16's Metal path (flat and IVF indexes, L2 and inner product), exact search in calls
  of at most 1,000 queries: its GPU memory is counted outside the process and returned only when it ends, and a
  call of 10,000 queries against a million vectors needs over 40 GB (it froze this 64 GB machine). Its GPU IVF is
  no faster than its CPU HNSW at matched recall in any case measured (batches of 10,000: SIFT 37,719 queries per
  second against 153,710; GloVe 38,559 against 40,092; Music-100 153,723 against 291,948; `faiss_metal.py`), so
  HNSW is the approximate baseline on the Mac.
- **On NVIDIA GPUs:** FAISS 1.14's GPU brute force and GPU IVF (`GpuIndexIVFFlat`, with as many lists as
  siann's). Its CAGRA index (`GpuIndexCagra`), in FAISS's builds with cuVS, was not measured; it runs cuVS's
  search, which [PLUGINS](PLUGINS.md#cuvs) compares with siann's.

## On a Mac

### Approximate search on a Mac

*Reproduce with `mac_faiss.py --dataset sift|music100|glove|dbpedia`.*

`siann.Index(xb, metric, recall=target, kind="graph", calibration_queries=...)` (`kind="ivf"` for GloVe at 0.99,
where the graph's widest search falls short), calibrated on 1,000 of each dataset's queries and timed on the other
9,000, against FAISS 1.16's HNSW. siann's queries per second as a multiple of FAISS's, and the path siann's
routing chose (`mac_faiss_*.txt`):

| Dataset | Target | 1 query | Batches of 100 | Batches of 9,000 |
| --- | --- | --- | --- | --- |
| SIFT1M (L2) | 0.95 | **1.30x**, CPU graph | 0.91x, CPU graph | **5.77x**, GPU graph |
| | 0.99 | **1.64x**, CPU graph | **1.20x**, CPU graph | **6.59x**, GPU graph |
| Music-100 (inner product) | 0.95 | **1.29x**, CPU IVF | **1.10x**, CPU graph | **4.85x**, GPU graph |
| | 0.99 | **3.59x**, CPU IVF | **2.34x**, CPU graph | **4.74x**, GPU IVF |
| GloVe (cosine) | 0.95 | **4.73x**, CPU IVF | **3.61x**, GPU IVF | **7.58x**, GPU IVF |
| | 0.99 | **2.14x†**, CPU IVF | **2.53x†**, GPU IVF | **3.41x†**, GPU IVF |
| DBpedia (cosine, 1,536 dimensions) | 0.95 | 0.96x, CPU graph | **1.63x**, GPU graph | **2.00x**, GPU IVF |
| | 0.99 | **1.73x**, CPU graph | **1.65x**, CPU graph | **2.26x**, GPU IVF |

The queries per second behind the ratios, siann / FAISS:

| Dataset | Target | 1 query | Batches of 100 | Batches of 9,000 |
| --- | --- | ---: | ---: | ---: |
| SIFT1M | 0.95 | 20,173 / 15,470 | 139,871 / 152,922 | 1,334,355 / 231,425 |
| | 0.99 | 10,663 / 6,521 | 86,939 / 72,597 | 619,865 / 94,070 |
| Music-100 | 0.95 | 19,700 / 15,315 | 147,661 / 133,684 | 1,008,154 / 207,879 |
| | 0.99 | 7,116 / 1,983 | 49,043 / 20,944 | 115,981 / 24,455 |
| GloVe | 0.95 | 2,561 / 541 | 21,381 / 5,920 | 48,408 / 6,388 |
| | 0.99 | 810 / 378 | 10,399 / 4,111 | 15,025 / 4,410 |
| DBpedia | 0.95 | 2,887 / 3,021 | 17,737 / 10,881 | 22,580 / 11,315 |
| | 0.99 | 679 / 393 | 2,717 / 1,645 | 3,785 / 1,673 |

FAISS's HNSW: bytes on SIFT (efSearch 41 and 110), float32 on Music-100 (52, 447) and GloVe (753, 1,024), float16
on DBpedia (62, 692). siann's recall is at or above FAISS's in every row. † FAISS's HNSW reaches at most 0.959 on
GloVe (efSearch 1,024), siann 0.989-0.990: there siann is faster at higher recall.

- **Single queries and small batches belong to the CPU,** through the graph, or the IVF split over 4 threads where
  its lists are few (Music-100, GloVe); large batches to the GPU.
- **FAISS leads in two cells:** SIFT's batches of 100 at recall 0.95, where its byte-vector HNSW is fastest, and
  DBpedia's single queries at 0.95, against its float16 HNSW (siann's CPU graph reads float16 rows too from 256
  dimensions).
- **What decides it:** HNSW touches 7-9 times fewer vectors than an IVF on SIFT and 4-5 times on GloVe, where its
  scattered reads cost it the difference (`dist_counts.py`); its work grows faster with recall than an IVF's; and
  the GPU pays a fixed cost per call that only large batches spread thin.

### Exact search on a Mac

*Reproduce with `mac_exact.py --case sift|glove|music100|sift-l1|gaussian-linf` (FAISS's GPU in a process of its
own: `--sides faiss-gpu`).*

`siann.Index(xb, metric)`, each path pinned, against FAISS 1.16's flat index on the CPU and, for L2 and inner
product, on the GPU through Metal. siann's neighbors match FAISS's in every case. Queries per second, each side's
fastest in bold, and the ratio of the two (`mac_exact_*.txt`):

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

- **FAISS leads on single L2 queries** (0.85x) through its GPU, and the two are level on cosine (1.01x): a single
  exact query is a matrix-vector product over a million rows, bound by memory.
- **L1 and L-infinity** have no fast path in FAISS (no matrix-multiply form, no Metal kernel): siann's own kernels
  lead 1.8-39 times. FAISS's L-infinity is three times its own L1's time.

## On NVIDIA GPUs

*Reproduce with `benchmarks/colab/nvidia_all.ipynb` (Kaggle or Colab, a T4), which embeds `nvidia_exact.py`,
`nvidia_ivf.py` and `nvidia_graph.py`.*

`backend="torch"` on a Tesla T4 (Kaggle), against FAISS 1.14 on the GPU, k = 10, queries per second, distinct
queries in each call (`nvidia_all_t4.txt`, siann 1.0.0).

### Exact search on NVIDIA GPUs

`siann.Index(xb, metric, backend="torch")` pinned to the GPU, against FAISS's GPU brute force (`GpuIndexFlat`), on
200,000 Gaussian vectors of 128 dimensions; siann / FAISS and the ratio:

| Metric | 1 query | Batches of 100 | Batches of 1,000 |
| --- | --- | --- | --- |
| L2 | 757 / 817: 0.93x | 29,607 / 34,615: 0.86x | 49,598 / 44,313: **1.12x** |
| Inner product | 982 / 1,085: 0.91x | 27,460 / 35,163: 0.78x | 49,120 / 45,783: **1.07x** |
| Cosine | 968 / 1,097: 0.88x | 26,933 / 35,031: 0.77x | 48,260 / 46,328: **1.04x** |
| L1 | 410 / 326: **1.26x** | 9,922 / 8,769: **1.13x** | 16,057 / 10,909: **1.47x** |
| L-infinity | 411 / 326: **1.26x** | 9,955 / 8,690: **1.15x** | 15,568 / 10,841: **1.44x** |

- **L1 and L-infinity lead at every batch size,** through siann's Triton kernel, which keeps each query's best k in
  registers, so no distance matrix is written.
- **L2, inner product and cosine** are cuBLAS's matrix multiply on both sides, then each side's selection: FAISS's
  leads up to batches of 100, siann's from 1,000. The same neighbors: siann's GPU results equal its CPU's and hold
  every one of FAISS's.

### The IVF on NVIDIA GPUs

`siann.Index(xb, "l2", backend="torch", recall=target, kind="ivf", calibration_queries=...)` over SIFT's first
200,000 vectors (1,789 lists, stored as bytes), calibrated on 1,000 of SIFT's queries and tested on the other
9,000, against FAISS's GPU IVF with as many lists at the smallest nprobe reaching siann's recall:

| Search | Recall | 1 query | Batches of 100 | Batches of 1,000 |
| --- | ---: | ---: | ---: | ---: |
| siann's IVF on the GPU, nprobe 36 | 0.953 | 2,147 | **153,107** | **257,216** |
| siann's IVF on the CPU, nprobe 36 | 0.953 | 3,957 | 13,898 | 15,277 |
| FAISS's GPU IVF, nprobe 36 | 0.954 | **7,862** | 84,717 | 94,177 |
| siann's IVF on the GPU, nprobe 84 | 0.990 | 2,119 | **97,365** | **129,999** |
| siann's IVF on the CPU, nprobe 84 | 0.990 | 3,073 | 8,023 | 8,347 |
| FAISS's GPU IVF, nprobe 82 | 0.990 | **6,538** | 40,602 | 42,631 |

- **In batches siann leads:** 1.81x and 2.73x at recall 0.95, 2.40x and 3.05x at 0.99, in batches of 100 and
  1,000.
- **Single queries are FAISS's** (0.47-0.50x): siann's GPU IVF pays a call's fixed cost over one query, and its
  CPU IVF runs on Kaggle's CPU. siann's graph on the CPU leads there (below).

### Graphs on NVIDIA GPUs

`siann.Index(xb, "l2", backend="torch", recall=target, kind="graph", calibration_queries=...)` on the same vectors
and queries, against FAISS's GPU IVF with as many lists at the smallest nprobe reaching the recall siann's GPU
search reached:

| Search | Recall | 1 query | Batches of 100 | Batches of 1,000 |
| --- | ---: | ---: | ---: | ---: |
| siann's graph on the GPU, target 0.95 (width 27) | 0.951 | 2,368 | **116,856** | **211,005** |
| siann's graph on the CPU, target 0.95 (ef 27) | 0.951 | **11,937** | 36,529 | 41,885 |
| FAISS's GPU IVF, nprobe 35 | 0.952 | 7,823 | 86,940 | 97,304 |
| siann's graph on the GPU, target 0.99 (width 63) | 0.990 | 1,454 | **82,055** | **135,808** |
| siann's graph on the CPU, target 0.99 (ef 64) | 0.990 | **6,722** | 21,253 | 23,276 |
| FAISS's GPU IVF, nprobe 81 | 0.990 | 6,462 | 41,162 | 43,470 |

- **siann leads at every batch size:** 1.34x and 2.17x at 0.95, 1.99x and 3.12x at 0.99 in batches of 100 and
  1,000 on the GPU; single queries on the CPU, 1.53x and 1.04x. The lead grows with recall, as an IVF's work does
  faster than a graph's.
- **siann routes accordingly:** batches below 16 queries to the graph on the CPU, larger ones to the GPU.

## On Linux

*Reproduce with the `x86_bench.yml` workflow (Actions, CPU benchmark on Linux, Run workflow), which runs
`x86_cpu.py` on GitHub's Linux runners; raw output in `results/x86_cpu_linux_*.txt`.*

siann's CPU paths against FAISS on GitHub's Linux runners, 4 threads each: an AMD EPYC 7763 (x86-64) and an ARM
processor. The data are synthetic, as the datasets are too large for a runner: 200,000 vectors of 128 dimensions
from 100 clusters in 16 dimensions, projected so that an IVF at recall 0.95 probes 9 of 1,789 lists, as on SIFT,
and 1,000 queries from the same clusters. FAISS's OpenBLAS threads are set to sleep after each call
(`OPENBLAS_THREAD_TIMEOUT=4`). Each figure is one pass on a shared machine, and passes differ by up to about 30%,
so read differences of that size as noise.

Exact search, siann's queries per second as a multiple of FAISS's flat index (siann's neighbors are FAISS's in
every case), by batch size:

| Metric | x86-64: 1 | 10 | 100 | 1,000 | ARM: 1 | 10 | 100 | 1,000 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L2 | 4.28 | 1.77 | 1.22 | 1.01 | 3.47 | 1.71 | 1.30 | 1.10 |
| inner product | 2.49 | 1.52 | 1.05 | 0.85 | 2.48 | 1.39 | 1.07 | 0.94 |
| L1 | 2.05 | 3.02 | 2.65 | 2.90 | 1.97 | 1.94 | 1.68 | 2.11 |
| L-infinity | 19 | 28 | 30 | 34 | 16 | 17 | 14 | 18 |

Approximate search by L2 through siann's IVF: `siann.Index(recall=0.95, kind="ivf")`, calibrated on 1,000 separate
queries, reaches recall 0.962 at nprobe 9; FAISS's IVF-Flat on as many lists 0.972 at nprobe 10, and its HNSW
(M 32) 0.968 at efSearch 12, the first settings at or above siann's recall. siann's queries per second as a
multiple of each:

| Against | x86-64: 1 | 10 | 100 | 1,000 | ARM: 1 | 10 | 100 | 1,000 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IVF-Flat | 4.06 | 0.84 | 0.69 | 0.91 | 3.10 | 0.67 | 0.57 | 0.60 |
| FAISS HNSW | 0.47 | 0.44 | 0.62 | 0.81 | 0.38 | 0.34 | 0.39 | 0.46 |

On these 4-thread machines siann's IVF leads FAISS's on single queries, 3.1-4.1 times, and trails it from 10
queries (0.57-0.91); these vectors suit a graph more than SIFT does, and FAISS's HNSW leads siann's IVF 1.2-2.9
times.

### The graph on Linux CPUs

*Reproduce with `OPENBLAS_THREAD_TIMEOUT=4 cpu_graph.py --dataset sift|music100 --build-index` (on Linux).*

On 4 Linux CPUs (a Docker container on the M3 Max, no GPU), siann's index and graph built there, against FAISS's
HNSW there; queries per second, siann / FAISS (`cpu_graph_built_linux.txt`):

| Dataset | 1 query | Batches of 10 | Batches of 100 |
| --- | ---: | ---: | ---: |
| SIFT1M (FAISS's HNSW on bytes) | 17,728 / 15,339 (**1.16x**) | 35,841 / 42,819 (0.84x) | 53,096 / 53,796 (0.99x) |
| Music-100 | 13,751 / 17,642 (0.78x) | 40,953 / 43,756 (0.94x) | 93,370 / 52,392 (**1.78x**) |

On Music-100 single queries go to the graph, which the IVF's single-threaded scan beats on that machine (15,700
against 12,600 per second, `search_overhead.py`): routing's timing of single queries there does not match what a
stream of different queries gets.

## Reproducing

With [Rust](https://rustup.rs) and [uv](https://docs.astral.sh/uv/) installed, `uv sync --group bench` builds
siann, Rust extension included, with the benchmarks' dependencies (FAISS, PyTorch, h5py); the datasets go in
`data/` ([DATASETS](DATASETS.md)). Then, from `benchmarks/`:

```sh
uv run --group bench python check_kernels.py                    # every kernel against NumPy's exact search
uv run --group bench python mac_exact.py --case sift            # exact search against FAISS, siann and FAISS's CPU
uv run --group bench python mac_faiss.py --dataset sift         # approximate search against FAISS's HNSW
```

uv rebuilds the extension when its Rust sources change. FAISS and PyTorch cannot share a process on macOS, so the
scripts that use both run each in a process of its own. The NVIDIA runs are notebooks for Kaggle or Colab
(`benchmarks/colab/`), the Linux runs a GitHub workflow.
