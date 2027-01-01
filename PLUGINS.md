# Plug-ins

*Part of the [siann documentation](README.md#documentation).*

siann builds and searches its graphs itself, on every device, for every metric. A plug-in is another library's
implementation of the same graphs, CAGRA, which siann can use beside its own: [cuVS](https://github.com/rapidsai/cuvs)
(NVIDIA's) on NVIDIA GPUs. It is not required, and it changes nothing siann can do; installed, it builds graphs
faster, and its search can serve them on the GPU in place of siann's, where you name it.

| Plug-in | Runs on | Install | Builds graphs | Searches graphs | Metrics |
| --- | --- | --- | --- | --- | --- |
| cuVS | NVIDIA GPUs, through PyTorch (`backend="torch"`) | `pip install cuvs-cu12 cupy-cuda12x --extra-index-url=https://pypi.nvidia.com` (or the CUDA 13 packages) | as fast as siann's at first, 0.9 s once warm in the same process (200,000 vectors on a T4) | on the GPU where named, level with siann's own in batches of 1,000, faster for the largest | L2, cosine, inner product |

## What siann does with a plug-in

**A plug-in builds the graph where named** (`graph_builder="cuvs"`): a CAGRA graph like siann's own, at
the same degree (`graph_degree=`, 64 by default, as cuVS's), built faster. By default (`graph_builder="auto"`) siann's builder
builds it whatever is installed, so that the same call gives the same graph on every machine; installing a plug-in
changes nothing until it is named. siann's own search serves a plug-in's graph, on the GPU as everywhere else
(`graph_search="siann"`, the default).

**The plug-in's search** serves the graph on the GPU instead where `graph_search=` names it: `"cuvs"`.
It is then the index's one GPU graph search ("gpu-graph"), calibrated to the recall target, with its
own width (siann's graphs often need a narrower search than the plug-in's for the same recall), and routed like
any path. Where it pays: cuVS's search is level with siann's in batches of 1,000 and faster for the largest. To
compare the two on your data, build one index with each.

## Choosing explicitly

`graph_builder=` takes `"auto"`, `"siann"` or `"cuvs"`, and `graph_search=` `"siann"` or `"cuvs"`, together or
apart:

```python
siann.Index(xb, "l2", recall=0.95, backend="torch", graph_builder="cuvs", graph_search="cuvs")  # cuVS builds and searches
siann.Index(xb, "l2", recall=0.95, backend="torch", graph_search="cuvs")       # siann builds, cuVS searches
siann.Index(xb, "l2", recall=0.95, backend="torch", graph_builder="cuvs")      # cuVS builds, siann searches
```

A plug-in is chosen even where it is slower: to compare it with siann's own, to keep a pipeline's graphs as the
plug-in builds them, or to search them as it does. One chosen where it cannot run is refused with the reason.

## A plug-in's graph, searched anywhere

A graph a plug-in built is saved in siann's own index file, its links beside the vectors, the IVF and the
calibration, so it travels as any siann index does:

- **On the CPU,** by siann's Rust search, called from Python on Linux, macOS or Windows or from a Rust service
  through the [siann crate](crates/siann/README.md), which loads the same file: the same search either way, with
  the same neighbors (tested on imported graphs).
- **On any GPU,** by siann's own search: Metal on Apple's GPU, Triton on NVIDIA's. A width not yet calibrated for
  that search, such as siann's on a graph cuVS built, is calibrated when the index loads.
- **Where the plug-in runs,** by its own search again, where installed.

So a graph built once on a fast GPU, by cuVS on an NVIDIA GPU, can be served from a Rust
service on the CPU, at the recall it was calibrated to. The other direction works too: cuVS searches siann's own
graphs (siann hands them to it through `cagra.from_graph`).

## Graphs built elsewhere

A graph cuVS built and saved, with no siann involved, becomes a siann index without being built again:

```python
index = siann.Index.from_cagra("graph.cagra", "l2", recall=0.95, calibration_queries=xq)
index.add(more_vectors)                   # linked into the graph at the next merge, without a rebuild
index.save("graph.siann")                 # served from Rust like any index
```

- **The file** is cuVS's (`cuvs.neighbors.cagra.save`, any of its formats from cuVS 25.08 to 26.12; source indices,
  where the file has them, become the index's ids), with the vectors (cuVS's default) or without them, then
  passed as `xb=` in the graph's order. siann reads it itself, wherever it runs, without cuVS. Vectors passed and stored must be equal; vectors
  passed alone are checked against the graph (each vector's links far nearer than other vectors), so that vectors
  in another order are refused. A cuVS file that stores its vectors compressed is refused: save it without them
  and pass them.
- **The metric** must suit the graph: `"l2"` from an L2 graph, `"ip"` from an inner-product one, `"cosine"` from any
  of the three. The plan names the graph's metric and where it came from.
- **The links are kept as built** where their number is one of siann's degrees (16, 32, 64, 128): cuVS's default 64
  stays 64, which searched 1.1-1.3 times as fast as 32 links on SIFT1M, GloVe-100 and NYTimes-256 on the CPU
  (`benchmarks/graph_degree.py`). Another number is pruned to the largest of those below it, and
  `from_cagra(..., graph_degree=32)` prunes to fewer, as siann's own build prunes its candidates (each list ordered
  nearest first, then CAGRA's detour counting): on SIFT's first 200,000, 64 links pruned so searched as fast as the
  64 at recall 0.95 and 0.99 (within 4%), where cutting to the first 32 was 16-19% slower at 0.99
  (`benchmarks/graph_import.py`). siann's GPU searches take any of these degrees; a graph kept with another number of
  links (fewer than 16) is searched on the CPU.
- **To study the graph as it was built,** `siann.read_cagra(path)` reads either file without making an index:
  a `siann.CagraGraph` with the links as built (all of cuVS's 64, none pruned; -1 for an empty slot), the metric,
  the dimensions, the vectors where the file holds them, and cuVS's source indices where it has them. A graph cuVS built on an NVIDIA GPU can then be
  analyzed, or searched by your own code, on a Mac or any CPU, beside siann's own graph of the same vectors.
- **From there it is a siann index:** calibrated, timed and routed on the machine it is loaded on, grown by
  `add()` (siann's extend links new vectors in), saved and served from Rust. On an M3 Max, cuVS's graph of SIFT's
  first 200,000 (built on a T4) imports in 3.1 s and grows to 300,000 by ten merges of 10,000 at 0.76-0.95 s each,
  every path calibrated to 0.95 again, and the saved file served by the Rust crate with the same neighbors
  (`benchmarks/cagra_scenario.py`).

Two things to know when building with cuVS directly:

- **Its default build can fail on large raw values.** Its first step (IVF-PQ) computes distances in float16, whose
  largest value is 65,504: on SIFT's raw coordinates (0-255) it overflows and the build stops ("Could not generate
  an intermediate CAGRA graph"). Build with `build_algo="nn_descent"`, or scale the vectors first.
- **Scaled vectors stay scaled.** A file saved after scaling holds the scaled vectors, so queries must be scaled the
  same way, and L2 and inner-product scores come back scaled.

## cuVS

cuVS is NVIDIA's GPU library for vector search; CAGRA is its graph index. siann uses it through PyTorch's CUDA
build. On a Tesla T4, 200,000 SIFT vectors (`benchmarks/notebooks/nvidia_cuvs.ipynb`, `nvidia_all_t4_3.2.0.txt`):

- **Builds** take 3.9 s, siann's 3.3-3.4 s, and 0.9 s once cuVS is warm in the same process.
- **Search, on SIFT's first 200,000 (siann 3.2.0, siann's 32-link graph):** siann's Triton search was 2.2-3.3 times
  cuVS's for single queries and 1.7-2.4 times in batches of 100; in batches of 1,000 siann's was 2-6% faster at
  recall 0.95, and cuVS's 4-6% faster at 0.99.
- **Search, on all of SIFT1M, cuVS's own graph (64 links) from cuVS's starting nodes** (siann 4.0.0.dev34, recall
  target 0.95, two cuVS builds; `nvidia_three_way.py`, `nvidia_release_t4_2.txt`): siann's Triton search is 1.9
  times cuVS's for single queries, but cuVS's is 1.6 times siann's in batches of 100 and 1.8-1.9 times in batches of
  1,000 and 4,000, at held-out recall 0.963 against siann's 0.955-0.958. With cuVS installed, the largest batches
  (from 2,048-4,096 queries on a T4, as routing measures at the build) go to its search.
- siann searches with cuVS's `single_cta` algorithm: its `auto` choice depends on the batch size, and a width
  calibrated through it did not hold at another size.
- **From cuVS's starting nodes:** `entries="cuvs"` (on `siann.Index` and `Index.from_cagra`) starts siann's
  searches, on the CPU and the GPU, from the nodes cuVS's single-CTA search starts every query from, so that siann's
  search and cuVS's can be compared on the same graph from the same starts (IMPLEMENTATION, "Searching on the CPU").

## HNSW graphs FAISS built

An HNSW graph [FAISS](https://github.com/facebookresearch/faiss) built (`faiss.IndexHNSWFlat`, or
`faiss.IndexHNSWCagra` at float32, searched from its bottom layer alone where its `base_level_only` says so; either
inside a `faiss.IndexIDMap`, whose ids the index keeps; by L2, inner product, L1 or L-infinity) becomes a siann index too, searched by siann's engine with its early-termination rules, which FAISS's own
HNSW search does not have (it stops by the width alone):

```python
index = siann.Index.from_hnsw("graph.faiss", "l2", recall=0.95, calibration_queries=xq)   # or the FAISS index
```

- **Searched as HNSW searches:** each query descends the upper layers greedily from HNSW's entry point, then siann's
  search runs on layer 0 from where the descent ends, over layer 0's links as built (2M per vector, none pruned).
  At the same width it finds what FAISS's own search finds, up to ties and rounding (tested), and faster: on the
  same storage 0.97-1.5 times FAISS's speed, and with distance-based termination 1.2-2.3 times at the same recall; as siann
  runs by default (its compressed rows and the rule its calibration keeps), 1.9-5.4 times on FAISS's best-tuned
  graphs of SIFT1M, GloVe-100 and NYTimes-256 (`benchmarks/faiss_factored.py`, `faiss_hnsw_rules.py`, an M3 Max). FAISS builds; siann never calls its search.
- **siann reads compressed rows by itself** (bytes where every coordinate is a whole number 0-255, float16 copies from
  256 dimensions), which searched FAISS's graphs of SIFT1M and NYTimes-256 1.2-1.9 times as fast as float32 rows.
- **Build the graph well:** efConstruction 200 rather than FAISS's default 40, which on NYTimes-256 could not reach
  recall 0.95 at any width (nor on GloVe-100 at M 16); M 32 was FAISS's fastest on all three datasets measured.
  HNSW's upper layers matter little to siann's search: the bottom layer alone, entered from spread vectors, needed
  the same width at the same recall.
- **No FAISS needed to read a file:** siann reads FAISS's file format itself (tested on files FAISS 1.7.4, 1.10.0
  and 1.16.0 wrote); an index passed in memory is read through FAISS (`faiss.serialize_index`). The saved siann
  index is not FAISS's, and loads, and is served from Rust, without FAISS. A FAISS index that stores its vectors
  compressed is refused.
- **The metric** must suit the graph: `"l2"` from an L2 graph, `"ip"` from an inner-product one, `"cosine"` from
  either (sensible where its vectors were normalized when it was built), `"l1"` and `"linf"` from an L1 and an
  L-infinity graph. An L1 graph FAISS built on a CPU is thus searched on an NVIDIA GPU with siann's rules, where cuVS
  has no L1 graph search (its CAGRA takes L2, inner product and cosine).
- **On the GPU, layer 0 alone:** the descent runs on the CPU; siann's GPU search (Metal, Triton) takes layer 0 as
  a graph from spread starting nodes, as it takes a CAGRA graph (the upper layers matter little there), its links
  padded to one of the GPU's degrees (FAISS's default M 12 gives 24, padded to 32 with empty slots, which change
  nothing found), its width and early-termination rules calibrated on their own. Added vectors join layer 0 by siann's extend; a rebuild (after removals, or a re-clustering)
  replaces the graph by a CAGRA graph siann builds.
- **No OpenMP on the serving side:** reading the file, loading the siann index and searching it start no OpenMP
  runtime, so a graph FAISS built is served beside PyTorch in one process. Only building it needs FAISS, whose
  OpenMP runtime and PyTorch's cannot both start in one process on macOS: build it in a process that has not run
  PyTorch, and pass siann the file.

## Carrying graphs between libraries

A graph index's graph can be written out for another library to search, whoever built it: siann, cuVS (imported
with `Index.from_cagra`) or FAISS (`Index.from_hnsw`).

```python
index.to_hnsw("graph.faiss")      # FAISS's format: faiss.read_index reads it, on any machine
index.to_cagra("graph.cagra")     # cuVS's: cuvs.neighbors.cagra.load reads it, on an NVIDIA GPU
```

- **To FAISS** (`to_hnsw`): a CAGRA graph, built by siann or cuVS, as FAISS's `IndexHNSWCagra` (FAISS 1.9 on), which
  FAISS searches on its bottom layer alone (from the nearest of 256 random nodes); an HNSW graph imported from FAISS
  as an `IndexHNSWFlat` with its upper layers (FAISS's own file again, but for its efConstruction and efSearch). The
  vectors are written as float32 rows (float16 with `dtype="float16"`) in the index's order (merged first); by L2, inner product (cosine as inner
  product over the normalized vectors, whose original norms are not kept), L1 or L-infinity; inside an `IndexIDMap` where the index has
  ids. FAISS's `efSearch` is set to siann's calibrated width. Tested against FAISS's own reader and search: FAISS
  1.10, 1.12 and 1.16 search a siann graph so exported at about the recall siann's calibration targeted.
- **To cuVS** (`to_cagra`): any graph as it is, in cuVS's CAGRA format `version` 6 (cuVS 26.08 to 26.12; 5 for cuVS
  25.12 to 26.06, 4 for 25.08 to 25.10: each cuVS reads its own format alone); an empty slot (as HNSW leaves them) as
  the all-ones id cuVS's search skips; an HNSW graph's upper layers left out, CAGRA having none; the vectors included
  as float32 (or float16, int8, uint8: `dtype=`, below); by L2, inner product or cosine; the index's ids as cuVS's source indices, which its searches return
  (beside the file, `path.ids.npy`, where they do not fit in uint32, or in format 4). Written as cuVS writes: format 5
  byte for byte the files cuVS 26.06 wrote, format 6 those cuVS 26.12 wrote; cuVS 26.06 and 26.12 read siann's files in
  their formats with every link and the ids (on a T4, `nvidia_files.py`, `nvidia_format6.py`).
- **What does not travel:** everything but the graph, the vectors, the ids and, for FAISS, one width. Neither has
  siann's early-termination rules, routes or calibration; what was tuned in siann is served as tuned where siann serves it
  (a saved siann index, from Python or from Rust).

### Converting between FAISS and cuVS

siann reads and writes both libraries' graph files itself, so a graph moves between them on any machine, with no
NVIDIA GPU and neither library installed for the conversion. `siann.convert` carries a graph without building an
index (no recall target, no calibration, no queries):

```python
siann.convert("graph.cagra", "graph.faiss")                  # cuVS's graph for FAISS's search on a CPU
siann.convert("index.faiss", "graph.cagra", graph_degree=32, version=5)   # FAISS's HNSW for cuVS (5: cuVS 25.12-26.06)
```

or from the command line, `python -m siann convert graph.cagra graph.faiss` (`--degree`, `--version`, `--ef-search`,
`--xb` for a cuVS file saved without its vectors). The format written follows the name (`.faiss` or `.index`, `.cagra`)
or `to=`. To also have FAISS's search width calibrated to a recall target, go through an index:

```python
index = siann.Index.from_cagra("graph.cagra", "l2", 0.95, xb=vectors, graph_degree=32)
index.to_hnsw("graph.faiss")                   # efSearch: siann's width calibrated to 0.95
```

- **Pruning** (`graph_degree=`, 16, 32, 64 or 128, fewer than the graph has): links pruned as siann's own build prunes its candidates, to a smaller
  graph without rebuilding it. An HNSW graph's upper layers are left out when its layer 0 is pruned (their links
  assume M); cuVS has none.
- **What is calibrated:** `siann.convert` calibrates nothing: FAISS's `efSearch` is written as the FAISS source's
  own, else FAISS's default (16), unless `ef_search=` sets it. Both imports calibrate siann's search width to the
  recall target on the calibration queries; `to_hnsw` writes it as FAISS's `efSearch`, close to the target under FAISS's own search, which starts
  from other vectors than siann's. cuVS's file holds no search setting: its `itopk_size` is set when searching.
- **The vectors' type** (`dtype=`, on `convert`, `to_hnsw` and `to_cagra`): by default `convert` keeps the
  source's where the target holds it, else float32. float16 is written in either format (FAISS's `IndexHNSWCagra` at
  Float16, FAISS 1.12 on), rounded; int8 and uint8 in cuVS's, only where every coordinate is an integer in range, so
  exactly: siann does not quantize.
- **What is lost:** FAISS's and cuVS's compressed storage (product and scalar quantizers beyond float16) is neither
  read nor written; an HNSW graph's upper layers do not go to cuVS; no search setting goes to cuVS.
- **Without siann:** FAISS's GPU build with cuVS converts a CAGRA graph it holds to an `IndexHNSWCagra`
  (`GpuIndexCagra.copyTo`), on the NVIDIA machine and at the degree built; cuVS's `cuvs.neighbors.hnsw.from_cagra`
  writes hnswlib's format. Neither converts FAISS's HNSW to a cuVS file, prunes, or reads a file the other wrote.

