# Benchmark scripts

These scripts produce every measurement in siann's docs: [BENCHMARKS.md](../BENCHMARKS.md) (siann against FAISS),
and the measurements behind [TUNING.md](../TUNING.md), [IMPLEMENTATION.md](../IMPLEMENTATION.md),
[PLUGINS.md](../PLUGINS.md) and [DATASETS.md](../DATASETS.md). Their raw output is in [results/](results/). Run them from this folder
after `uv sync --group bench` (from the top of the repository), as `uv run --group bench python <script>`;
`--help` lists each one's options. The datasets go in `../data` ([DATASETS.md](../DATASETS.md)). Each result
records the siann that produced it: its version and, run from this checkout, its commit (`provenance.py`; "-dirty"
where siann's sources had uncommitted changes), since the version stays the last release's while the next is made.

Times are for an Apple M3 Max, where the Mac numbers were measured; the NVIDIA numbers come from the notebooks in
[notebooks/](notebooks/), run on a T4 on Kaggle or Colab, and the Linux numbers from `x86_cpu.py` on GitHub's runners
(`x86_bench.yml`). Runs on the full datasets take from a few minutes to about an hour; the options to run on fewer vectors (`--base`) or queries (`--queries`) are in
each script's `--help`.

## Comparisons behind the recommendations

siann against FAISS, and siann's own measurements beside the features they describe.

| Script | What it measures | Where in the docs |
| --- | --- | --- |
| `backends.py` | Exact search every way it can run (FAISS, siann's GPU kernels on each backend and its Rust code, each framework's built-in operations), one process per backend | not in the docs (a design measurement) |
| `blas_l2.py` | Exact L2 and inner product on the CPU through NumPy's BLAS and siann's Rust top-k, against FAISS | IMPLEMENTATION, On the CPU |
| `build_memory.py` | Where an index's memory goes while it is built, by phase (macOS): the process's footprint, the engine's and Python's allocations, MLX's active and cached GPU memory; `--cache-cap` for MLX's cache limit, `--brief` for one line with search speed | CHANGELOG; the cache cap's docstring (`siann._memory`) |
| `ivf_cpu.py` | siann's CPU and GPU IVFs against FAISS's IVF and HNSW, at single queries, batches of 100 and one large batch | not in the docs (a design measurement) |
| `ivf_torch.py` | The PyTorch GPU IVF, run by `ivf_cpu.py` in a process of its own | not in the docs (a design measurement) |
| `faiss_metal.py` | FAISS's Metal GPU path (exact search, IVF-Flat), in stages from tiny to SIFT1M; exact-search calls kept to 1,000 queries | BENCHMARKS, FAISS at its best |
| `x86_cpu.py` | siann's CPU path against FAISS on synthetic vectors, on any machine; run on GitHub's Linux runners (x86-64 and ARM) by the `x86_bench.yml` workflow, with a baseline x86-64 build alongside the published AVX2 one | BENCHMARKS, On Linux; DEVELOPMENT, the x86-64-v3 build |
| `gpu_width_cost.py` | The GPU graph search's cost per query by width: why GPU calls are sized per width band (`siann._pace.band`) | CHANGELOG, 2.5.1 (`gpu_width_cost.txt`) |
| `route_defaults.py` | Routing's defaults (no timing) scored against the fastest path measured at each batch size, on every pinned measurement in the results | TUNING, Approximate search; CHANGELOG, 2.5.0 (`route_defaults.txt`, `routing_2.5.0_*.txt`) |
| `knn_scans.py` | The graph build's first step (each vector's 64 nearest) by each scan, interleaved, and whether `fastest_path` picks the fastest | `fastest_path`'s docstring (`knn_scans_linux.txt`, `knn_scans_mac.txt`) |
| `knn_scan_graphs.py` | Whether the build's first step changes the graph: graphs built with the CPU's scan and the GPU's (float16 lists) compared, links, widths, held-out recall and distances | IMPLEMENTATION, Graph; DEVELOPMENT, Consistency (`knn_scan_graphs_mac.txt`) |
| `ivf_lists_float16.py` | Whether the GPU's float16 IVF lists change what an IVF index finds: the nprobe calibrated on the GPU and on the CPU, the share of queries whose 10 nearest differ, recall (counts, no timing) | IMPLEMENTATION, Saving and loading; DEVELOPMENT, Consistency (`ivf_lists_float16_mac.txt`) |
| `degree_cost.py` | What the graph's degree costs: siann's graph index at 32 and 64 links built with its defaults, three builds a side in fresh processes, alternated: build time, peak memory, saved size, calibrated widths | IMPLEMENTATION, Graph; `graph_degree=`'s docstring (`degree_cost_mac.txt`) |
| `metal_rules.py` | The early-termination rules tuned for siann's GPU search against the CPU's: settings kept, distances saved, held-out recall, on GloVe-100's first 200,000 (counts, no timing) | IMPLEMENTATION, Searching on the GPU (`metal_rules_mac.txt`) |
| `release_compare.py` | siann's releases against each other on one machine (each from PyPI, or a wheel built there, in its own environment): the build, and every CPU path and routing at 1, 100 and 1,000 queries; run before a release that changes a library or backend under siann; `--paths` times only some (paths timed in one process affect one another) | CHANGELOG, 2.3.1 (`release_compare_linux.txt`, `release_compare_mac.txt`) and 2.4.0 (`release_compare_2.4.0_*.txt`) |
| `mac_exact.py` | Exact search against FAISS on a Mac, every path pinned (siann's CPU and GPU, FAISS's CPU and Metal GPU), at 1 query, 100 and 10,000, for L2, cosine, inner product, L1 and L-infinity | BENCHMARKS, Exact search on a Mac; README, How it compares |
| `mac_faiss.py` | siann alone against FAISS on a Mac, every path pinned, recall 0.95 and 0.99: FAISS's HNSW on the CPU and its IVF on the GPU (Metal, in a process of its own), timed interleaved | BENCHMARKS, Approximate search on a Mac; README, How it compares |
| `index_recall.py` | `siann.Index(recall=)` on the full datasets: recall on the real queries, what it chose, speed by batch size; `--gpu torch` on PyTorch | not in the docs (a design measurement) |
| `nvidia_cuvs.py` | cuVS as siann's plug-in on an NVIDIA GPU: cuVS's and siann's graphs, searched by cuVS and by siann's Triton search, each pinned; cuVS's search algorithms; run by `notebooks/nvidia_cuvs.ipynb` and `notebooks/nvidia_all.ipynb` | PLUGINS, cuVS; README, How it compares |
| `cpu_blas.py` | Exact L2 on the CPU: siann's Rust kernel, NumPy's BLAS with Rust's ranking, and the BLAS called from Rust; with siann or NumPy imported first | IMPLEMENTATION, On the CPU |
| `metal_graph.py` | siann's graph search on Apple's GPU against mlxvs's, on the same graph and rows, at the same widths; `--spread` and `--slots` for the kernel's design choices | PLUGINS, mlxvs; IMPLEMENTATION, Graph |
| `metal_degree.py` | siann's Metal graph search over graphs of 32 and 64 links (`graph_degree=`), at matched held-out recall, interleaved | IMPLEMENTATION, Graph (`metal_degree_mac.txt`) |
| `cagra_scenario.py` | A graph cuVS built alone (`data/sift_200k.cagra`, from `cuvs_export.py`) imported on a Mac with `siann.Index.from_cagra`, calibrated and timed on Metal and the CPU (siann's searches alone), saved, and searched by siann's Rust serving code with the same neighbors as Python | not in the docs (the import, end to end) |
| `graph_extend.py` | siann's graph extend against a rebuild: SIFT's first 200,000 grown to 300,000 by ten merges, from siann's graph and cuVS's; `--mlxvs` also mlxvs's graph grown by mlxvs's extend and by siann's | IMPLEMENTATION, Changing an index; PLUGINS, mlxvs |
| `graph_rules.py` | The CPU graph search's early-termination rules (Adaptive Beam Search, Terminus, both), as calibration tunes them, timed against the width alone at matched held-out recall, on siann's graphs and HNSW graphs FAISS built | IMPLEMENTATION, Graph; README |
| `faiss_hnsw_rules.py` | FAISS's search of its own HNSW graphs against siann's search of the same graphs, without a rule (at FAISS's width: the engine alone) and with Adaptive Beam Search (at matched held-out recall: the rule) | IMPLEMENTATION, Graph; README |
| `faiss_factored.py` | siann against FAISS on the CPU one factor at a time: end to end (FAISS's HNSW at M 16/32, efConstruction 40/200, float32/compressed, its fastest built three times), the engine on FAISS's own graph, the rule, CAGRA's graph against HNSW's, and compression | README; IMPLEMENTATION, Graph |
| `graph_degree.py` | Graphs under one engine at matched degree: siann's CAGRA graph with 32 and 64 links against FAISS's best-tuned HNSW (M 32, efConstruction 200), same storage, matched recall | IMPLEMENTATION, Graph |
| `graph_entry.py` | HNSW's hierarchy against its construction: FAISS's HNSW graph searched by siann with the descent and from spread entry vectors with the upper layers off, beside siann's degree-64 CAGRA graph, at matched recall | IMPLEMENTATION, Graph |
| `graph_import.py` | cuVS's 64-link graph searched as built, pruned to 32 by siann, and cut to 32, against siann's own graph, by siann's Rust search at matched recall | not in the docs (the pruning decision) |
| `mlxvs_export.py` | Graphs built by mlxvs alone (no siann) and saved as mlxvs saves them, by L2, inner product (float16) and cosine (64 links), over the cuVS fixtures' vectors: the test fixtures in `python/tests/mlxvs_files` | not in the docs (files for importing outside graphs) |
| `cuvs_export.py` | Graphs built by cuVS alone (no siann) on an NVIDIA GPU and saved as cuVS saves them: SIFT's first 200,000 by L2 with cuVS's defaults, and small Gaussian fixtures for each metric and degree, with and without the vectors; each file read back record by record; run by `notebooks/nvidia_cuvs_export.ipynb` | not in the docs (files for importing outside graphs) |
| `nvidia_exact.py` | Exact search on an NVIDIA GPU (`backend="torch"`), checked against the CPU, against FAISS's GPU brute force; run by `notebooks/nvidia_exact.ipynb` and `notebooks/nvidia_all.ipynb` | Exact search on NVIDIA GPUs |
| `nvidia_ivf.py` | The IVF on an NVIDIA GPU: siann's Triton scan and a scan in PyTorch's built-in operations, against siann's CPU IVF and FAISS's GPU IVF at the same recall; run by `notebooks/nvidia_ivf.ipynb` and `notebooks/nvidia_all.ipynb` | The IVF on NVIDIA GPUs; IMPLEMENTATION, On the GPU and Graph |
| `nvidia_graph.py` | `siann.Index`'s graph on an NVIDIA GPU, on the GPU and the CPU, against FAISS's GPU IVF at the same recall; run by `notebooks/nvidia_graph.ipynb` and `notebooks/nvidia_all.ipynb` | Graphs on NVIDIA GPUs |
| `graph_build.py` | Graph builds: siann's, mlxvs's and cuVS's graphs over the same vectors, the width each needs for recall 0.95 and its speed there; `--metric l1|linf --ivf` against siann's IVF; `--only-siann` without a GPU; `--knn-nprobe` for the first step | IMPLEMENTATION, Graph; PLUGINS, mlxvs |
| `graph_calibration.py` | How a target calibrated on 1,000 queries holds on 9,000 others, for the IVF and the graph on each device | TUNING, Calibration |
| `cpu_graph.py` | siann's CPU graph against FAISS's HNSW, on a Mac or on Linux (`--build-index` builds there) | BENCHMARKS, The graph on Linux CPUs |
| `single_query_gap.py` | How repeating a few queries flatters single-query speed, HNSW more than siann | BENCHMARKS, Setup |
| `search_overhead.py` | Per-call overhead of each search path, measured directly | BENCHMARKS, The graph on Linux CPUs |
| `builtin_ivf.py` | The IVF with each framework's built-in operations only, against the same IVF on siann's custom kernels, on MLX and PyTorch | not in the docs (a design measurement) |
| `torch_select_ab.py` | The PyTorch GPU IVF against MLX's on the same lists | not in the docs (a design measurement) |

## Measurements behind siann's defaults

| Script | What it decides | Where |
| --- | --- | --- |
| `exact_routing.py` | Exact search's default profile: where the CPU beats the GPU, by metric and batch size | [TUNING.md](../TUNING.md), Exact search |
| `ivf_routing.py` | Approximate search's routes on each dataset, and how they move with nprobe | not in the docs (a design measurement) |
| `index_routing_ab.py` | Routing measured per index against fixed thresholds, on the same index | not in the docs (a design measurement) |
| `drift.py` | An IVF trained on part of a collection with the rest inserted into its lists, against one re-clustered on the same contents: recall, list balance, speed, and the cost of inserting | not in the docs (a design measurement) |
| `add_remove.py` | What adding and removing vectors costs: searches with a buffer and with masked rows, merges and compaction | not in the docs (a design measurement) |
| `memory.py` | Peak memory of one search by path, batch size and index size, and of a merge | not in the docs (a design measurement) |
| `gpu_chunks.py` | GPU searches split into chunks within a memory budget against one call: speed, memory, identical neighbors | not in the docs (a design measurement) |
| `grow.py` | An index grown from empty by `add()`, against one built from scratch on the same vectors: recall, speed, the cost of adding | not in the docs (a design measurement) |
| `ip_lists.py` | Inner-product lists assigned by L2 rather than by inner product | not in the docs (a design measurement) |
| `coarse_blas.py` | A batch's coarse step on the CPU through BLAS against the Rust one: same neighbors (`--check`), speed by path and threads, and siann.Index against FAISS's IVF-Flat on the same lists (`--ab`) | not in the docs (a design measurement) |
| `cpu_small_batch.py` | The Rust exact kernel on small batches, with outputs checked bit for bit (`cpu_small_batch_ab.txt`, dividing the base among threads or not, is from siann 2.0.0's version of it) | IMPLEMENTATION, On the CPU |
| `compile_cost.py` | What a new batch size costs the GPU kernels (sizes passed at run time) | not in the docs (a design measurement) |

## Ideas that do not pay

Ideas measured and not kept; each script's docstring says what it found.

| Script | What it tried |
| --- | --- |
| `lsh_l1.py` | LSH for L1 (Cauchy random projections) on SIFT1M |
| `faer_gemm/`, `numpy_gemm.py` | A matrix multiply in safe Rust (faer) instead of BLAS, on exact L2 search's shapes (IMPLEMENTATION, On the CPU) |
| `kernel_variants.py` | A fused L1 kernel (distance and selection in one pass), checked by `check_kernels.py` |

## Profiling and analysis

| Script | What it shows | Where in the docs |
| --- | --- | --- |
| `profile_l2.py` | Where exact L2 spends its time per tile, in MLX and PyTorch | not in the docs (a design measurement) |
| `samply_top.py` | A summary of a samply profile | not in the docs (a design measurement) |
| `dist_counts.py` | Distance computations per query at matched recall, IVF against HNSW | BENCHMARKS, Approximate search on a Mac |
| `faiss_blas.py` | FAISS's BLAS threshold, which slows its L2 below 128 dimensions | not in the docs (a design measurement) |
| `faiss_sq8_query.py` | Whether FAISS rounds the query for its byte lists | not in the docs (a design measurement) |

## Data, checks and shared code

| Script | What it does |
| --- | --- |
| `check_kernels.py` | Every kernel and index against NumPy's exact search; run after any kernel change |
| `ivf_gpu.py` | `--check`: the GPU IVF against NumPy (run by `check_kernels.py`); without it, recall and speed by nprobe |
| `prepare_dbpedia.py` | Builds the DBpedia OpenAI dataset as ann-benchmarks does |
| `dataset_stats.py` | The facts DATASETS.md states about each dataset |
| `choice_bench.py` | How close siann's own choices (method, device, scan, by batch size) come to the best path found by trying them all, at recall targets 0.90, 0.95 and 0.99; checkpointed (about 1.5-2 hours for all four datasets) |
| `cuvs_import.py`, `mlxvs_import.py` | IVF-Flat indexes built by cuVS and by mlxvs, read into siann's file format, loaded and searched |
| `make_notebook_*.py` | Write the notebooks in `notebooks/` (each finishing within 5 minutes with Run All, but `nvidia_all.ipynb`: the four NVIDIA notebooks in one, for a release candidate on TestPyPI, about 15-20 minutes), embedding the scripts they run so that the two cannot drift apart; `notebook_cells.py` holds their shared cells |
| `datasets.py` | Loads the datasets (shared) |
| `exact.py` | FAISS's exact search and the MLX exact path, shared by the comparisons |
| `engine.py` | siann's engine (`siann._cpu.Core`) as the benchmarks call it: exact search, an IVF over given lists, a graph over given links, each by one pinned CPU path (shared) |
| `numpy_blas.py` | Exact L2 through NumPy's BLAS ranked by siann's Rust top-k (shared by `blas_l2.py`, `cpu_blas.py`, `check_kernels.py`) |
| `timing.py` | `interleaved`, the way the benchmarks compare candidates (every candidate in every round, the order reversed every other round, other inputs each round; medians and spreads), and `throughput`, shared by the IVF comparisons |
