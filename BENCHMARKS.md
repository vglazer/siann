# Benchmarks

*Part of the [siann documentation](README.md#documentation).*

siann against [FAISS](https://github.com/facebookresearch/faiss) (Meta's similarity-search library), the
strongest option for each case, on a Mac, on an NVIDIA GPU and on Linux CPUs: exact search returning FAISS's
neighbors, approximate search at matched recall. The [README](README.md#flexible-and-still-fast) sums the results up;
this page has the measurements behind them, each with the script that reproduces it (in
[benchmarks/](benchmarks/), raw output in [benchmarks/results/](benchmarks/results/)).
[IMPLEMENTATION](IMPLEMENTATION.md) explains where the speed comes from; siann's own measurements, such as how
well calibration holds or how fast a graph grows, are with the features they describe ([TUNING](TUNING.md),
[IMPLEMENTATION](IMPLEMENTATION.md), [PLUGINS](PLUGINS.md)).

## Key findings

Every ratio compares the same device: siann's CPU against FAISS's CPU, siann's GPU against FAISS's GPU.

- **Graph search on a Mac's CPU, one factor at a time** (FAISS's HNSW tuned): end to end, siann as it runs by
  default is 1.1-1.7 times FAISS's fastest configuration; on FAISS's own HNSW graph, siann's search is 0.97-1.5
  times FAISS's on the same storage, 1.2-2.3 times with distance-based termination, and 1.9-5.4 times as siann runs by
  default; under one engine, siann's CAGRA graph is level with FAISS's best HNSW graph on SIFT and GloVe at matched
  degree and slower on NYTimes ([Graph search on a Mac's CPU](#graph-search-on-a-macs-cpu-one-factor-at-a-time)).
- **Approximate search on a Mac, each library's fastest path** (FAISS's HNSW in its default build): siann's CPU leads
  FAISS's HNSW in 21 of 24 cases, 1.1-4.3 times, and is level on one (DBpedia's single queries at 0.95); FAISS
  leads GloVe's batches at 0.99, where siann's recall is higher (0.57-0.62 times). On the GPU, siann leads FAISS's GPU IVF from batches of 100, 2.4-36 times, and trails it on
  single queries (0.30-0.76 times; siann routes those to its CPU)
  ([Approximate search on a Mac](#approximate-search-on-a-mac-each-librarys-fastest-path)).
- **Exact search on a Mac:** on the CPU siann leads in all 15 cases, 1.05-11.4 times; on the GPU (L2, cosine and
  inner product: FAISS has none for L1 and L-infinity) it leads from 100 queries, 2.6-6.0 times, and on single
  inner-product queries (1.97 times), while FAISS's GPU leads on single L2 and cosine queries (0.68 and 0.75 times) ([Exact search on a Mac](#exact-search-on-a-mac)).
- **On an NVIDIA GPU (a T4):** siann's IVF and graph lead FAISS's GPU IVF 1.3-3.1 times in batches, and trail it on
  single queries (0.22-0.28 times; siann routes those to its CPU); in exact search FAISS leads for L2, cosine and
  inner product at every batch size measured (by 2-9% at 1,000), siann for L1 and L-infinity throughout ([On NVIDIA GPUs](#on-nvidia-gpus)).
- **On 4 Linux CPUs:** siann's exact search leads at small batches and for L1 and L-infinity; for approximate
  search siann's IVF leads FAISS's IVF on x86-64 and on single queries, FAISS's IVF edges ahead on ARM at 10 and 100
  queries, FAISS's HNSW leads siann's IVF in every case, and siann's graph is 0.95-1.49 times FAISS's HNSW, ahead in 5
  of 6 cases
  ([On Linux](#on-linux)).
- **The speed is siann's own code, not the framework it runs on:** written with MLX's or PyTorch's built-in
  operations, every GPU backend is slower than FAISS on the CPU ([IMPLEMENTATION](IMPLEMENTATION.md#each-path-is-fast)).

## Setup

| Platform | Measured on | What it can and cannot show |
| --- | --- | --- |
| macOS, Apple silicon | a dedicated Apple M3 Max (16 CPU cores, 40-core GPU, 64 GB), quiet during each run | every Mac number; other Apple chips are not measured |
| NVIDIA GPUs | a Tesla T4 rented on Kaggle, in runs of about 5 minutes | one older, smaller GPU, and collections of 200,000 vectors |
| Linux | GitHub's shared 4-CPU runners (an AMD EPYC and an ARM processor), and a 4-CPU Docker container on the M3 Max | how siann compares on a small machine, smaller than a typical laptop (4 shared virtual CPUs); noisy (passes differ by up to about 30%), and nothing about large servers |
| Windows | not benchmarked (tested on every commit) | |

- **Data:** SIFT1M (L2), GloVe-100 (cosine), Music-100 (inner product), DBpedia OpenAI 1M (cosine, 1,536
  dimensions) and Gaussian vectors ([DATASETS](DATASETS.md)); k = 10 throughout.
- **Recall** at 10 counts a returned neighbor as correct when it is no farther than the exact 10th nearest, so that
  ties broken differently (common on SIFT's integer data) are not misses.
- **Timing:** each path pinned (`search(path=...)`), each query searched once, after a warm-up on others; repeating
  a few queries keeps their rows in the caches and flatters HNSW about twice as much as siann
  (`single_query_gap.py`). Repeated runs differ by up to 15% on the Mac, so smaller differences there are noise.
- **siann's optional plug-in** (cuVS) is not used: siann's own builder and search throughout. With and without
  it: [PLUGINS](PLUGINS.md).

### FAISS at its best

Every comparison uses FAISS's strongest option for the case, set up as it is fastest:

- **On the CPU:** its flat index for exact search; for approximate search HNSW (M 32), its strongest CPU method,
  plain and compressed (bytes, `QT_8bit_direct`, on SIFT; float16 elsewhere), whichever is faster, at the smallest
  efSearch reaching siann's recall. Compression speeds its HNSW up 1.6-2.3 times on SIFT. Its graph is built with
  FAISS's default efConstruction, 40, except in the comparison one factor at a time, which tries M 16 and 32 and
  efConstruction 40 and 200: M 32 with efConstruction 200 was fastest on every dataset, and efConstruction 40 could
  not reach recall 0.95 on NYTimes-256 at all.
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

### Graph search on a Mac's CPU, one factor at a time

*Reproduce with `faiss_factored.py`, `faiss_hnsw_rules.py --cases hnswbest-sift hnswbest-glove hnswbest-nytimes` and
`graph_degree.py`.*

Each row varies one thing and holds the rest equal, all candidates of a dataset timed in the same interleaved rounds
(seven, the median), recall 0.95 on 9,000 held-out queries, an Apple M3 Max, siann 3.3 (unreleased), FAISS 1.16.
FAISS's HNSW is built with M 16 and 32, efConstruction 40 and 200, float32 and compressed, its fastest built three
times (`faiss_factored_*.json`, `faiss_hnsw_rules_best.json`, `graph_degree_*.json`). Single queries / batches of
1,000:

| Row: varies (held equal) | SIFT1M | GloVe-100 | NYTimes-256 |
| --- | ---: | ---: | ---: |
| End to end: siann as by default / FAISS's fastest (data, recall) | **1.28 / 1.12** | **1.70 / 1.62** | **1.36 / 1.52** |
| Engine: siann / FAISS on FAISS's graph (graph, float32 rows, width) | **1.13 / 1.13** | **1.50 / 1.34** | 0.97 / **1.06** |
| siann with distance-based termination / FAISS on FAISS's graph (graph, float32 rows, recall) | **1.18 / 1.19** | **2.22 / 2.00** | **2.16 / 2.30** |
| siann as by default / FAISS on FAISS's graph (graph, recall) | **2.25 / 2.41** | **2.20 / 1.95** | **3.35 / 5.36** |
| Graph: siann's CAGRA, 32 links / FAISS's best HNSW (siann's engine, storage, recall) | **1.12 / 1.03** | 0.77 / 0.82 | 0.49 / 0.51 |
| Graph: siann's CAGRA, 64 links / FAISS's best HNSW (the same) | **1.08 / 1.05** | 0.97 / 0.97 | 0.64 / 0.65 |
| Compression: siann's rows / float32 (siann's engine, graph, width) | **1.80 / 1.88** (bytes) | (float32) | **1.24 / 1.83** (float16) |

FAISS's fastest was M 32, efConstruction 200 on all three, compressed on SIFT1M and NYTimes-256. On FAISS's graph
siann's search returns FAISS's results at the same width, up to ties and rounding. HNSW's lead on NYTimes-256 lies
in its bottom layer, not its hierarchy (`graph_entry.py`: entered from spread vectors, the bottom layer needs the
same width as with the descent).

### Approximate search on a Mac, each library's fastest path

*Reproduce with `mac_faiss.py --dataset sift|music100|glove` and `mac_faiss.py --dataset dbpedia --no-faiss-gpu`.*

`siann.Index(xb, metric, recall=target, kind="graph", calibration_queries=..., tune=True)` (`kind="ivf"` for GloVe
at 0.99, where the graph's widest search falls short), tuned on this machine, calibrated on 1,000 of each dataset's
queries and timed on the other 9,000, each path pinned, interleaved with FAISS 1.16 (three rounds, the median),
siann 3.2.0. FAISS is set to the smallest efSearch (HNSW) or nprobe (GPU IVF) whose recall reaches the lowest siann's
paths reached, so FAISS's recall is at or just above siann's. siann's fastest CPU path's queries per second as a
multiple of FAISS's HNSW on the CPU, and that path (`mac_faiss_*_3.2.0.txt`):

| Dataset | Target | 1 query | Batches of 100 | Batches of 9,000 |
| --- | --- | --- | --- | --- |
| SIFT1M (L2) | 0.95 | **1.38x**, graph | **1.25x**, graph | **1.30x**, graph |
|  | 0.99 | **1.59x**, graph | **1.37x**, graph | **1.46x**, graph |
| Music-100 (inner product) | 0.95 | **1.21x**, graph | **1.25x**, graph | **1.28x**, graph |
|  | 0.99 | **2.29x**, graph | **1.99x**, graph | **2.25x**, graph |
| GloVe (cosine) | 0.95 | **4.33x**, IVF split over threads | **2.87x**, graph | **3.19x**, graph |
|  | 0.99 | **2.16x†**, IVF split over threads | 0.62x†, IVF list-major | 0.57x†, IVF list-major |
| DBpedia (cosine, 1,536 dimensions) | 0.95 | 1.00x, graph | **1.13x**, graph | **1.13x**, graph |
|  | 0.99 | **1.71x**, graph | **1.72x**, graph | **1.73x**, graph |

On the GPU, siann's fastest GPU path against FAISS's GPU IVF (`IndexIVFFlat` moved to the GPU through Metal, as many
lists as siann's IVF, in a process of its own):

| Dataset | Target | 1 query | Batches of 100 | Batches of 9,000 |
| --- | --- | --- | --- | --- |
| SIFT1M (L2) | 0.95 | 0.70x, graph | **3.99x**, graph | **28.50x**, graph |
|  | 0.99 | 0.59x, graph | **6.46x**, graph | **35.85x**, graph |
| Music-100 (inner product) | 0.95 | 0.76x, IVF query-major | **2.42x**, IVF query-major | **7.86x**, graph |
|  | 0.99 | 0.44x, IVF query-major | **2.98x**, IVF query-major | **6.99x**, graph |
| GloVe (cosine) | 0.95 | 0.32x, IVF query-major | **3.87x**, IVF list-major | **8.09x**, IVF list-major |
|  | 0.99 | 0.30x, IVF query-major | **5.79x**, IVF list-major | **7.77x**, IVF list-major |

DBpedia has no GPU row: FAISS's GPU IVF, whose process holds its own copies of the vectors, does not fit in 64 GB
beside the rest of the comparison. The queries per second behind the CPU ratios, siann's CPU / FAISS's HNSW, and
siann's GPU (its fastest GPU path) beside them:

| Dataset | Target | 1 query | Batches of 100 | Batches of 9,000 | siann's GPU: 1 / 100 / 9,000 |
| --- | --- | ---: | ---: | ---: | ---: |
| SIFT1M | 0.95 | 23,219 / 16,798 | 189,042 / 150,965 | 286,520 / 220,074 | 2,031 / 141,895 / 1,396,007 |
|  | 0.99 | 10,895 / 6,853 | 97,545 / 71,272 | 132,339 / 90,947 | 1,066 / 84,844 / 583,212 |
| Music-100 | 0.95 | 19,592 / 16,190 | 163,412 / 130,745 | 260,453 / 203,338 | 2,669 / 151,729 / 892,879 |
|  | 0.99 | 6,496 / 2,839 | 59,753 / 30,040 | 82,483 / 36,605 | 796 / 42,723 / 122,954 |
| GloVe | 0.95 | 2,434 / 563 | 17,161 / 5,975 | 21,058 / 6,601 | 303 / 18,724 / 44,275 |
|  | 0.99 | 816 / 377 | 2,611 / 4,220 | 2,605 / 4,579 | 100 / 9,778 / 14,463 |
| DBpedia | 0.95 | 3,017 / 3,006 | 12,569 / 11,108 | 13,050 / 11,557 | 415 / 20,399 / 22,702 |
|  | 0.99 | 659 / 384 | 2,900 / 1,686 | 2,964 / 1,714 | 47 / 2,545 / 4,990 |

FAISS's HNSW: bytes on SIFT (efSearch 40 and 111), float32 on Music-100 (52, 312) and GloVe (723, 1,024), float16
on DBpedia (62, 692). † FAISS's HNSW reaches at most 0.959 on GloVe (efSearch 1,024), siann 0.989: there siann's
figure is at higher recall.

- **Single queries and small batches belong to the CPU,** through the graph, or the IVF split over threads where
  its lists are few (GloVe); large batches to the GPU, which pays a fixed cost per call: FAISS's GPU IVF leads on
  single queries (0.30-0.76 times siann's GPU), siann's GPU leads from batches of 100, 2.4-36 times.
- **Where FAISS's HNSW leads:** GloVe's batches at 0.99, where siann's IVF reaches 0.989 and FAISS's HNSW 0.959; on
  DBpedia's single queries at 0.95 the two are level (1.00 times).
- **Tuning changes little on this Mac:** siann's defaults were measured on it; tuned, every rate is within 0.96-1.03
  times the untuned run's (`mac_faiss_*_3.1.0_untuned.txt`).
- **What decides it:** HNSW touches 7-9 times fewer vectors than an IVF on SIFT and 4-5 times on GloVe, where its
  scattered reads cost it the difference (`dist_counts.py`); its work grows faster with recall than an IVF's; and
  the GPU pays a fixed cost per call that only large batches spread thin.

### Exact search on a Mac

*Reproduce with `mac_exact.py --case sift|glove|music100|sift-l1|gaussian-linf` (FAISS's GPU in a process of its
own: `--sides faiss-gpu`).*

`siann.Index(xb, metric)`, each path pinned, against FAISS 1.16's flat index on the CPU and, for L2 and inner
product, on the GPU through Metal (L2, cosine and inner product siann 3.2.1, L1 and L-infinity siann 3.2.0; each
path's median over three interleaved rounds, FAISS's GPU at 10,000 queries in one round: each of its calls holds its
memory until the process ends). siann's neighbors match FAISS's in every case. Queries per second, each side's
fastest in bold, and siann's against FAISS's on the same device (`mac_exact_*.txt`):

| Case | Batch | siann CPU | siann GPU | FAISS CPU | FAISS GPU | CPU ratio | GPU ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SIFT1M, L2 | 1 | **241** | 152 | 118 | **224** | **2.04x** | 0.68x |
|  | 100 | 4,074 | **9,956** | 760 | **3,816** | **5.36x** | **2.61x** |
|  | 10,000 | 5,886 | **22,297** | 2,839 | **3,701** | **2.07x** | **6.03x** |
| GloVe, cosine | 1 | **261** | 159 | 120 | **212** | **2.17x** | 0.75x |
|  | 100 | 5,389 | **9,578** | 705 | **3,395** | **7.64x** | **2.82x** |
|  | 10,000 | 5,489 | **18,931** | 2,556 | **3,510** | **2.15x** | **5.39x** |
| Music-100, inner product | 1 | 307 | **481** | **268** | 244 | **1.14x** | **1.97x** |
|  | 100 | 4,469 | **18,001** | 1,135 | **4,050** | **3.94x** | **4.44x** |
|  | 10,000 | 6,439 | **23,607** | **6,113** | 4,214 | **1.05x** | **5.60x** |
| SIFT1M, L1 | 1 | **241** | 196 | **119** |  | **2.04x** |  |
|  | 100 | 1,328 | **9,081** | **680** |  | **1.95x** |  |
|  | 10,000 | 1,611 | **11,279** | **682** |  | **2.36x** |  |
| 200,000 Gaussian, L-infinity | 1 | **1,195** | 696 | **105** |  | **11.38x** |  |
|  | 100 | 5,168 | **32,487** | **1,096** |  | **4.72x** |  |
|  | 10,000 | 6,423 | **44,101** | **1,225** |  | **5.24x** |  |

- **FAISS's GPU leads on single L2 and cosine queries** (0.68x and 0.75x): a single exact query is a
  matrix-vector product over a million rows, bound by memory, and siann's GPU is slower there than its own CPU,
  which leads FAISS's CPU (2.04x and 2.17x).
- **On the CPU, siann leads every case;** its narrowest lead is inner product in batches of 10,000 (1.05x).
- **Tuning neither helps nor hurts exact search on the CPU** (SIFT1M by L1, a tuned index against an untuned one,
  seven interleaved rounds: 1.00x at 1, 100 and 10,000 queries; `tune_check.py`, `tune_check_sift-l1.txt`).
- **L1 and L-infinity** have no fast path in FAISS (no matrix-multiply form, no Metal kernel): siann's CPU leads
  FAISS's 1.9-11.4 times, and FAISS has no GPU path to compare siann's with. FAISS's L-infinity is three times its own L1's time.
  Against FAISS's fastest, its CPU, siann's GPU runs L1 13-17 times as fast in batches of 100 and 10,000 (9,081
  against 680 and 11,279 against 682 queries per second) and L-infinity 30-36 times (32,487 against 1,096 and 44,101
  against 1,225).

## On NVIDIA GPUs

*Reproduce with `benchmarks/notebooks/nvidia_all.ipynb` (Kaggle or Colab, a T4), which embeds `nvidia_exact.py`,
`nvidia_ivf.py` and `nvidia_graph.py`.*

`backend="torch"` on a Tesla T4 (Kaggle), against FAISS 1.14 on the GPU, k = 10, queries per second, distinct
queries in each call, each comparison's candidates timed together in interleaved rounds (`nvidia_all_t4_3.2.0.txt`,
siann 3.2.0, one run).

### Exact search on NVIDIA GPUs

`siann.Index(xb, metric, backend="torch")` pinned to the GPU, against FAISS's GPU brute force (`GpuIndexFlat`), on
200,000 Gaussian vectors of 128 dimensions; siann / FAISS and the ratio:

| Metric | 1 query | Batches of 100 | Batches of 1,000 |
| --- | --- | --- | --- |
| L2 | 929 / 1,044: 0.89x | 27,684 / 35,556: 0.78x | 46,210 / 46,928: 0.98x |
| Inner product | 951 / 1,075: 0.88x | 26,072 / 36,013: 0.72x | 44,252 / 47,471: 0.93x |
| Cosine | 946 / 1,079: 0.88x | 25,287 / 36,155: 0.70x | 44,784 / 49,088: 0.91x |
| L1 | 392 / 319: **1.23x** | 9,780 / 8,582: **1.14x** | 15,162 / 10,809: **1.40x** |
| L-infinity | 382 / 316: **1.21x** | 9,328 / 8,455: **1.10x** | 14,655 / 10,651: **1.38x** |

- **L1 and L-infinity lead at every batch size,** through siann's Triton kernel, which keeps each query's best k in
  registers, so no distance matrix is written.
- **L2, inner product and cosine** are cuBLAS's matrix multiply on both sides, then each side's selection: FAISS's
  leads at every batch size measured, by 2-9% at 1,000 queries. The same neighbors: siann's GPU results equal its CPU's and hold
  every one of FAISS's.

### The IVF on NVIDIA GPUs

`siann.Index(xb, "l2", backend="torch", recall=target, kind="ivf", calibration_queries=...)` over SIFT's first
200,000 vectors (1,789 lists, stored as bytes), calibrated on 1,000 of SIFT's queries and tested on the other
9,000, against FAISS's GPU IVF with as many lists at the smallest nprobe reaching siann's recall:

| Search | Recall | 1 query | Batches of 100 | Batches of 1,000 |
| --- | ---: | ---: | ---: | ---: |
| siann's IVF on the GPU, nprobe 36 | 0.953 | 1,839 | **138,418** | **254,457** |
| siann's IVF on the CPU, nprobe 36 | 0.953 | 3,282 | 12,103 | 13,800 |
| FAISS's GPU IVF, nprobe 36 | 0.954 | **6,948** | 83,886 | 94,182 |
| siann's IVF on the GPU, nprobe 84 | 0.990 | 1,770 | **94,357** | **131,192** |
| siann's IVF on the CPU, nprobe 84 | 0.990 | 2,678 | 7,601 | 7,968 |
| FAISS's GPU IVF, nprobe 82 | 0.990 | **6,213** | 40,498 | 42,894 |

- **In batches siann leads:** 1.65x and 2.70x at recall 0.95, 2.33x and 3.06x at 0.99, in batches of 100 and
  1,000.
- **Single queries are FAISS's** (siann's GPU IVF 0.26x and 0.28x): siann's GPU pays a call's fixed cost over one
  query, so siann routes single queries to its CPU. FAISS's CPU was not measured on Kaggle, so there is no
  same-device ratio for siann's CPU.

### Graphs on NVIDIA GPUs

`siann.Index(xb, "l2", backend="torch", recall=target, kind="graph", calibration_queries=...)` on the same vectors
and queries, against FAISS's GPU IVF with as many lists at the smallest nprobe reaching the recall siann's GPU
search reached:

| Search | Recall | 1 query | Batches of 100 | Batches of 1,000 |
| --- | ---: | ---: | ---: | ---: |
| siann's graph on the GPU, target 0.95 (width 27) | 0.951 | 2,157 | **116,637** | **213,219** |
| siann's graph on the CPU, target 0.95 (ef 27) | 0.951 | **11,946** | 41,538 | 47,145 |
| FAISS's GPU IVF, nprobe 35 | 0.952 | 7,693 | 87,677 | 98,220 |
| siann's graph on the GPU, target 0.99 (width 63) | 0.990 | 1,381 | **81,408** | **137,705** |
| siann's graph on the CPU, target 0.99 (ef 63) | 0.990 | 6,206 | 22,138 | 24,299 |
| FAISS's GPU IVF, nprobe 81 | 0.990 | **6,420** | 41,443 | 43,798 |

- **siann leads in batches:** 1.33x and 2.17x at 0.95, 1.96x and 3.14x at 0.99 in batches of 100 and 1,000 on the
  GPU. The lead grows with recall, as an IVF's work does faster than a graph's. On single queries siann's GPU graph
  trails (0.28x and 0.22x).
- **siann routes accordingly:** small batches to the graph on the CPU (below 32 queries at 0.95, below 16 at 0.99,
  as measured at the build), larger ones to the GPU.

## On Linux

*Reproduce with the `x86_bench.yml` workflow (Actions, CPU benchmark on Linux, Run workflow), which runs
`x86_cpu.py` on GitHub's Linux runners; raw output in `results/x86_cpu_linux_*.txt`.*

siann's CPU paths against FAISS on GitHub's Linux runners, 4 threads each: an AMD EPYC 9V45 (x86-64; GitHub
assigns the processor: earlier runs had an Intel Xeon Platinum 8573C and an AMD EPYC 7763) and an ARM processor,
siann 3.2.0 tuned on each (`tune=True`; `index.tune()` for exact search), FAISS 1.16.1. The data are synthetic, as the datasets are too large for a runner: 200,000 vectors of 128 dimensions
from 100 clusters in 16 dimensions, projected so that an IVF at recall 0.95 probes 9 of 1,789 lists, as on SIFT,
and 1,000 queries from the same clusters. FAISS's OpenBLAS threads are set to sleep after each call
(`OPENBLAS_THREAD_TIMEOUT=4`). Each figure is one pass on a shared machine, and passes differ by up to about 30%,
so read differences of that size as noise.

Exact search, siann's queries per second as a multiple of FAISS's flat index (siann's neighbors are FAISS's in
every case), by batch size:

| Metric | x86-64: 1 | 10 | 100 | 1,000 | ARM: 1 | 10 | 100 | 1,000 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L2 | 2.46 | 1.75 | 2.80 | 3.11 | 3.78 | 1.16 | 1.04 | 0.91 |
| inner product | 1.49 | 1.69 | 2.54 | 2.92 | 1.90 | 0.91 | 0.92 | 0.83 |
| L1 | 1.48 | 1.94 | 1.81 | 2.07 | 4.99 | 1.91 | 1.66 | 2.07 |
| L-infinity | 27 | 30 | 28 | 36 | 35 | 16 | 14 | 17 |

Approximate search by L2 through siann's IVF: `siann.Index(recall=0.95, kind="ivf")`, calibrated on 1,000 separate
queries, reaches recall 0.962 at nprobe 9; FAISS's IVF-Flat on as many lists 0.972 at nprobe 10, and its HNSW
(M 32) 0.968 at efSearch 12, the first settings at or above siann's recall. siann's queries per second as a
multiple of each:

| Against | x86-64: 1 | 10 | 100 | 1,000 | ARM: 1 | 10 | 100 | 1,000 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FAISS IVF-Flat | 6.22 | 1.78 | 1.26 | 1.72 | 6.31 | 0.83 | 0.94 | 1.05 |
| FAISS HNSW | 0.66 | 0.62 | 0.68 | 0.96 | 0.76 | 0.40 | 0.69 | 0.82 |

On x86-64 siann's IVF leads FAISS's at every batch size, 1.26-6.2 times; on ARM it leads on single queries (6.3
times) and at 1,000 (1.05), and FAISS's edges ahead at 10 and 100 (0.83-0.94). These vectors suit a graph more than
SIFT does: FAISS's HNSW leads siann's IVF 1.04-2.5 times. Tuning matters on these small machines: untuned, siann's
defaults sent single queries to a path 0.59 times as fast as the fastest there on x86-64 and 0.78 times on ARM;
tuned, both take the fastest (`x86_cpu_linux_*_3.1.0_untuned.txt`). The x86-64 processor changes between runs, so
runs on it do not compare.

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
(`benchmarks/notebooks/`), the Linux runs a GitHub workflow.
