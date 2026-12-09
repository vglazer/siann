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

- **Approximate search on a Mac:** siann leads FAISS's HNSW in all 24 cases, 1.1-7.3 times, at the same or
  higher recall; large batches go to the GPU, 1.9-7.3 times
  ([Approximate search on a Mac](#approximate-search-on-a-mac)).
- **Exact search on a Mac:** siann leads from 100 queries, 2.3-5.3 times for L2, cosine and inner product; for L1
  and L-infinity, which FAISS has no fast path for, 1.8-38 times at every batch size. FAISS's GPU leads on single L2
  queries (0.85 times) ([Exact search on a Mac](#exact-search-on-a-mac)).
- **On an NVIDIA GPU (a T4):** siann's IVF and graph lead FAISS's GPU IVF 1.5-3.3 times in batches, and siann's
  CPU graph leads it on single queries; in exact search FAISS leads for L2 up to batches of 100 and for cosine and
  inner product at every batch size measured (by 3-4% at 1,000), siann for L2 from 1,000 and for L1 and
  L-infinity throughout ([On NVIDIA GPUs](#on-nvidia-gpus)).
- **On 4 Linux CPUs:** siann's exact search leads at small batches and for L1 and L-infinity; for approximate
  search FAISS's HNSW leads siann's IVF in 7 of 8 cases, and siann's graph is 0.95-1.49 times FAISS's HNSW, ahead
  in 5 of 6 cases
  ([On Linux](#on-linux)).
- **The speed is siann's own code, not the framework it runs on:** written with MLX's or PyTorch's built-in
  operations, every GPU backend is slower than FAISS on the CPU ([IMPLEMENTATION](IMPLEMENTATION.md#each-path-is-fast)).

## Setup

| Platform | Measured on | What it can and cannot show |
| --- | --- | --- |
| macOS, Apple silicon | a dedicated Apple M3 Max (16 CPU cores, 40-core GPU, 64 GB), quiet during each run | every Mac number; other Apple chips are not measured |
| NVIDIA GPUs | a Tesla T4 rented on Kaggle, in runs of about 5 minutes | one older, smaller GPU, and collections of 200,000 vectors |
| Linux | GitHub's shared 4-CPU runners (an AMD EPYC and an ARM processor), and a 4-CPU Docker container on the M3 Max | how siann compares on a small machine; noisy (passes differ by up to about 30%), and nothing about large servers |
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
| SIFT1M (L2) | 0.95 | **1.55x**, CPU graph | **1.45x**, CPU graph | **6.20x**, GPU graph |
| | 0.99 | **1.63x**, CPU graph | **1.54x**, CPU graph | **6.43x**, GPU graph |
| Music-100 (inner product) | 0.95 | **1.32x**, CPU graph | **1.35x**, CPU graph | **4.65x**, GPU graph |
| | 0.99 | **2.24x**, CPU graph | **2.10x**, CPU graph | **3.61x**, GPU graph |
| GloVe (cosine) | 0.95 | **4.65x**, CPU IVF | **3.32x**, GPU IVF | **7.27x**, GPU IVF |
| | 0.99 | **2.04x†**, CPU IVF | **2.29x†**, GPU IVF | **3.12x†**, GPU IVF |
| DBpedia (cosine, 1,536 dimensions) | 0.95 | **1.08x**, CPU graph | **1.85x**, GPU graph | **1.95x**, GPU IVF |
| | 0.99 | **1.79x**, CPU graph | **1.73x**, CPU graph | **2.97x**, GPU IVF |

The queries per second behind the ratios, siann / FAISS:

| Dataset | Target | 1 query | Batches of 100 | Batches of 9,000 |
| --- | --- | ---: | ---: | ---: |
| SIFT1M | 0.95 | 23,316 / 15,070 | 219,853 / 151,640 | 1,382,568 / 222,875 |
| | 0.99 | 10,460 / 6,412 | 108,904 / 70,826 | 568,908 / 88,544 |
| Music-100 | 0.95 | 20,581 / 15,554 | 174,795 / 129,495 | 914,224 / 196,432 |
| | 0.99 | 6,906 / 3,087 | 61,856 / 29,461 | 127,570 / 35,321 |
| GloVe | 0.95 | 2,405 / 517 | 18,755 / 5,651 | 44,348 / 6,099 |
| | 0.99 | 793 / 389 | 9,754 / 4,255 | 14,416 / 4,614 |
| DBpedia | 0.95 | 3,310 / 3,064 | 20,389 / 11,041 | 22,433 / 11,533 |
| | 0.99 | 662 / 370 | 2,853 / 1,650 | 5,013 / 1,689 |

FAISS's HNSW: bytes on SIFT (efSearch 40 and 111), float32 on Music-100 (52, 312) and GloVe (753, 1,024), float16
on DBpedia (62, 692). siann's recall is at or above FAISS's in every row. † FAISS's HNSW reaches at most 0.959 on
GloVe (efSearch 1,024), siann 0.989-0.990: there siann is faster at higher recall.

- **Single queries and small batches belong to the CPU,** through the graph, or the IVF split over 4 threads where
  its lists are few (GloVe); large batches to the GPU.
- **The closest cell is DBpedia's single queries at 0.95** (1.08x), against FAISS's float16 HNSW (siann's CPU graph
  reads float16 rows too from 256 dimensions).
- **What decides it:** HNSW touches 7-9 times fewer vectors than an IVF on SIFT and 4-5 times on GloVe, where its
  scattered reads cost it the difference (`dist_counts.py`); its work grows faster with recall than an IVF's; and
  the GPU pays a fixed cost per call that only large batches spread thin.

### Exact search on a Mac

*Reproduce with `mac_exact.py --case sift|glove|music100|sift-l1|gaussian-linf` (FAISS's GPU in a process of its
own: `--sides faiss-gpu`).*

`siann.Index(xb, metric)`, each path pinned, against FAISS 1.16's flat index on the CPU and, for L2 and inner
product, on the GPU through Metal (siann 2.3.0). siann's neighbors match FAISS's in every case. Queries per second, each side's
fastest in bold, and the ratio of the two (`mac_exact_*.txt`):

| Case | Batch | siann CPU | siann GPU | FAISS CPU | FAISS GPU | Ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SIFT1M, L2 | 1 | **196** | 151 | 118 | **230** | 0.85x |
|  | 100 | 3,372 | **8,959** | 836 | **3,948** | 2.27x |
|  | 10,000 | 4,680 | **22,243** | 2,841 | **4,199** | 5.30x |
| GloVe, cosine | 1 | **214** | 159 | 121 | **214** | 1.00x |
|  | 100 | 2,633 | **8,514** | 774 | **3,536** | 2.41x |
|  | 10,000 | 4,337 | **18,875** | 2,517 | **3,623** | 5.21x |
| Music-100, inner product | 1 | 276 | **483** | **267** | 252 | 1.81x |
|  | 100 | 3,688 | **18,090** | 1,138 | **4,220** | 4.29x |
|  | 10,000 | 5,125 | **23,460** | **6,507** | 4,540 | 3.61x |
| SIFT1M, L1 | 1 | **213** | 196 | **117** |  | 1.81x |
|  | 100 | 1,737 | **9,046** | **679** |  | 13.3x |
|  | 10,000 | 2,041 | **11,638** | **674** |  | 17.3x |
| 200,000 Gaussian, L-infinity | 1 | **930** | 704 | **105** |  | 8.86x |
|  | 100 | 5,997 | **32,080** | **1,097** |  | 29.3x |
|  | 10,000 | 6,727 | **44,179** | **1,148** |  | 38.5x |

- **FAISS leads on single L2 queries** (0.85x) through its GPU, and the two are level on cosine (1.00x): a single
  exact query is a matrix-vector product over a million rows, bound by memory.
- **L1 and L-infinity** have no fast path in FAISS (no matrix-multiply form, no Metal kernel): siann's own kernels
  lead 1.8-38 times. FAISS's L-infinity is three times its own L1's time.

## On NVIDIA GPUs

*Reproduce with `benchmarks/colab/nvidia_all.ipynb` (Kaggle or Colab, a T4), which embeds `nvidia_exact.py`,
`nvidia_ivf.py` and `nvidia_graph.py`.*

`backend="torch"` on a Tesla T4 (Kaggle), against FAISS 1.14 on the GPU, k = 10, queries per second, distinct
queries in each call (`nvidia_all_t4.txt`, siann 2.3.0).

### Exact search on NVIDIA GPUs

`siann.Index(xb, metric, backend="torch")` pinned to the GPU, against FAISS's GPU brute force (`GpuIndexFlat`), on
200,000 Gaussian vectors of 128 dimensions; siann / FAISS and the ratio:

| Metric | 1 query | Batches of 100 | Batches of 1,000 |
| --- | --- | --- | --- |
| L2 | 761 / 837: 0.91x | 28,190 / 34,124: 0.83x | 47,955 / 44,092: **1.09x** |
| Inner product | 958 / 1,066: 0.90x | 26,258 / 34,643: 0.76x | 44,049 / 45,816: 0.96x |
| Cosine | 965 / 1,079: 0.89x | 25,872 / 34,448: 0.75x | 44,228 / 45,546: 0.97x |
| L1 | 394 / 314: **1.26x** | 9,771 / 8,433: **1.16x** | 15,234 / 10,501: **1.45x** |
| L-infinity | 397 / 312: **1.27x** | 9,428 / 8,365: **1.13x** | 14,808 / 10,429: **1.42x** |

- **L1 and L-infinity lead at every batch size,** through siann's Triton kernel, which keeps each query's best k in
  registers, so no distance matrix is written.
- **L2, inner product and cosine** are cuBLAS's matrix multiply on both sides, then each side's selection: FAISS's
  leads up to batches of 100; at 1,000 siann's leads for L2 and trails by 3-4% for inner product and cosine. The same neighbors: siann's GPU results equal its CPU's and hold
  every one of FAISS's.

### The IVF on NVIDIA GPUs

`siann.Index(xb, "l2", backend="torch", recall=target, kind="ivf", calibration_queries=...)` over SIFT's first
200,000 vectors (1,789 lists, stored as bytes), calibrated on 1,000 of SIFT's queries and tested on the other
9,000, against FAISS's GPU IVF with as many lists at the smallest nprobe reaching siann's recall:

| Search | Recall | 1 query | Batches of 100 | Batches of 1,000 |
| --- | ---: | ---: | ---: | ---: |
| siann's IVF on the GPU, nprobe 36 | 0.953 | 2,133 | **147,919** | **247,573** |
| siann's IVF on the CPU, nprobe 36 | 0.953 | 3,605 | 14,534 | 15,102 |
| FAISS's GPU IVF, nprobe 36 | 0.954 | **7,561** | 84,090 | 93,079 |
| siann's IVF on the GPU, nprobe 84 | 0.990 | 2,150 | **93,034** | **121,359** |
| siann's IVF on the CPU, nprobe 84 | 0.990 | 3,138 | 8,390 | 8,279 |
| FAISS's GPU IVF, nprobe 82 | 0.990 | **6,484** | 39,888 | 41,933 |

- **In batches siann leads:** 1.76x and 2.66x at recall 0.95, 2.33x and 2.89x at 0.99, in batches of 100 and
  1,000.
- **Single queries are FAISS's** (0.48x): siann's GPU IVF pays a call's fixed cost over one query, and its
  CPU IVF runs on Kaggle's CPU. siann's graph on the CPU leads there (below).

### Graphs on NVIDIA GPUs

`siann.Index(xb, "l2", backend="torch", recall=target, kind="graph", calibration_queries=...)` on the same vectors
and queries, against FAISS's GPU IVF with as many lists at the smallest nprobe reaching the recall siann's GPU
search reached:

| Search | Recall | 1 query | Batches of 100 | Batches of 1,000 |
| --- | ---: | ---: | ---: | ---: |
| siann's graph on the GPU, target 0.95 (width 27) | 0.951 | 2,375 | **124,936** | **224,418** |
| siann's graph on the CPU, target 0.95 (ef 27) | 0.951 | **12,887** | 42,644 | 46,645 |
| FAISS's GPU IVF, nprobe 35 | 0.952 | 7,691 | 83,918 | 93,183 |
| siann's graph on the GPU, target 0.99 (width 63) | 0.990 | 1,453 | **84,160** | **140,474** |
| siann's graph on the CPU, target 0.99 (ef 63) | 0.990 | **7,344** | 24,350 | 26,094 |
| FAISS's GPU IVF, nprobe 81 | 0.990 | 6,550 | 40,345 | 42,469 |

- **siann leads at every batch size:** 1.49x and 2.41x at 0.95, 2.09x and 3.31x at 0.99 in batches of 100 and
  1,000 on the GPU; single queries on the CPU, 1.68x and 1.12x. The lead grows with recall, as an IVF's work does
  faster than a graph's.
- **siann routes accordingly:** batches below 16 queries to the graph on the CPU, larger ones to the GPU.

## On Linux

*Reproduce with the `x86_bench.yml` workflow (Actions, CPU benchmark on Linux, Run workflow), which runs
`x86_cpu.py` on GitHub's Linux runners; raw output in `results/x86_cpu_linux_*.txt`.*

siann's CPU paths against FAISS on GitHub's Linux runners, 4 threads each: an AMD EPYC 9V45 (x86-64; GitHub assigns the processor, and earlier runs had a 7763) and an ARM
processor. The data are synthetic, as the datasets are too large for a runner: 200,000 vectors of 128 dimensions
from 100 clusters in 16 dimensions, projected so that an IVF at recall 0.95 probes 9 of 1,789 lists, as on SIFT,
and 1,000 queries from the same clusters. FAISS's OpenBLAS threads are set to sleep after each call
(`OPENBLAS_THREAD_TIMEOUT=4`). Each figure is one pass on a shared machine, and passes differ by up to about 30%,
so read differences of that size as noise.

Exact search, siann's queries per second as a multiple of FAISS's flat index (siann's neighbors are FAISS's in
every case), by batch size:

| Metric | x86-64: 1 | 10 | 100 | 1,000 | ARM: 1 | 10 | 100 | 1,000 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L2 | 2.35 | 1.99 | 3.04 | 3.15 | 4.09 | 1.23 | 1.06 | 0.89 |
| inner product | 1.38 | 1.52 | 2.80 | 3.12 | 2.43 | 0.94 | 0.93 | 0.81 |
| L1 | 1.72 | 1.98 | 1.79 | 2.23 | 1.92 | 1.99 | 1.84 | 2.21 |
| L-infinity | 28 | 32 | 29 | 35 | 15 | 16 | 14 | 18 |

Approximate search by L2 through siann's IVF: `siann.Index(recall=0.95, kind="ivf")`, calibrated on 1,000 separate
queries, reaches recall 0.962 at nprobe 9; FAISS's IVF-Flat on as many lists 0.972 at nprobe 10, and its HNSW
(M 32) 0.968 at efSearch 12, the first settings at or above siann's recall. siann's queries per second as a
multiple of each:

| Against | x86-64: 1 | 10 | 100 | 1,000 | ARM: 1 | 10 | 100 | 1,000 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IVF-Flat | 6.32 | 1.24 | 1.15 | 1.50 | 4.81 | 0.83 | 0.95 | 1.04 |
| FAISS HNSW | 0.71 | 0.58 | 0.72 | 1.21 | 0.67 | 0.38 | 0.65 | 0.82 |

On these 4-thread machines siann's IVF leads FAISS's on single queries, 4.8-6.3 times, and from 10 queries leads
it on x86-64 (1.15-1.50) and is about level on ARM (0.83-1.04); these vectors suit a graph more than SIFT does,
and FAISS's HNSW leads siann's IVF 1.2-2.6 times but for batches of 1,000 on x86-64, where siann's leads 1.21
times (siann 2.3.1, FAISS 1.16.1).

### The graph on Linux CPUs

*Reproduce with `OPENBLAS_THREAD_TIMEOUT=4 cpu_graph.py --dataset sift|music100 --build-index` (on Linux).*

On 4 Linux CPUs (a Docker container on the M3 Max, no GPU), siann's index and graph built there, against FAISS's
HNSW there (siann 2.3.1, FAISS 1.16.1); queries per second, siann / FAISS (`cpu_graph_built_linux.txt`):

| Dataset | 1 query | Batches of 10 | Batches of 100 |
| --- | ---: | ---: | ---: |
| SIFT1M (FAISS's HNSW on bytes) | 20,045 / 15,185 (**1.32x**) | 40,752 / 42,818 (0.95x) | 61,955 / 53,378 (**1.16x**) |
| Music-100 | 20,293 / 14,810 (**1.37x**) | 42,552 / 37,307 (**1.14x**) | 90,378 / 60,709 (**1.49x**) |

siann searches through its graph but for Music-100's batches of 100, which routing sends to the IVF; siann's recall
is 0.959 on SIFT (FAISS's 0.961), and on Music-100 0.947 through the graph and 0.941 through the IVF (FAISS's
0.948 and 0.942).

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
