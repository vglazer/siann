# Changelog

siann's releases, newest first. From 1.0.0 the API (the names `siann` exports, and the Rust crate's documented
serving API) changes only with a new major version. Earlier releases are described on
[GitHub](https://github.com/vglazer/siann/releases).

## Unreleased (5.0.0)

- **Breaking: the early-termination rules are named by what they read.** `stop="distance"` (distance-based
  termination: a search stops once its next candidate lies well beyond the nearest found) and `stop="rank"`
  (rank-based termination: once expansions have stopped putting nodes among the nearest found) replace 4.x's
  `stop="abs"` and `stop="terminus"`; `"auto"`, `"none"`, `"both"` and the settings (`gamma`, `patience`, `depth`,
  `tau`, `beta`, `epsilon`) are unchanged. The old values are refused with the new one named, at the build and for one
  search; `index.stop["rule"]` returns `"distance"`, `"rank"`, `"both"` or `"none"`, and the plan names the rules the
  same way. Each family's published rules are settings of it, credited in IMPLEMENTATION in order of appearance
  (distance-based: NGT, GGNN, ParlayANN, Adaptive Beam Search; rank-based: Proxima, Patience in Proximity, KBest,
  Terminus). Searches, results and defaults are unchanged.
- **Breaking, the Rust crate:** the rules' types are named the same way: `DistanceRule` (was `Stop`), `RankRule` (was
  `Terminus`), `RankWeights` (was `Decay`), `RANK_DEPTH` (was `TERMINUS_DEPTH`) and `REFERENCE_RANK` (was `STOP_K`);
  `Rules`' fields are `distance_rule` and `rank_rule`, and `Graph::set_distance_rule` / `distance_rule` /
  `set_rank_rule` / `rank_rule` and `Index::set_graph_rank_rule` replace the methods named after `stop` and `terminus`.
- Indexes saved by siann 4.x (and 3.3) load as saved: what calibration tried under "abs" and "terminus" (or 3.3's
  "pip") is read as "distance" and "rank", on the CPU and the GPU.
- **The graph search on NVIDIA GPUs in CUDA:** `siann.cuda_graph`, the design of the Metal kernel (one warp per query,
  candidates and computed vectors in shared memory, the rules checked before each expansion), compiled at run time
  through CuPy's NVRTC. The Triton search stays the default: the CUDA search is faster on some graphs and slower on
  others (on a T4, 1.5-2.1 times the Triton search's speed on GloVe-100, 0.3-0.5 times on DBpedia's 1,536
  dimensions), so `index.tune()` times both on the machine and keeps the CUDA search only where it is faster; a saved
  index keeps the choice (`SIANN_NVIDIA_GRAPH=cuda` or `triton` forces one). The neighbors are the same; only the speed
  differs. CuPy comes with the extras `siann[cuda12]` and `siann[cuda13]` (for the machine's CUDA version); the plan
  names the search in use.

## 4.3.1

- **The trace records which vectors entered the search's best:** `GraphTrace.kept` (per vector seen, whether it
  entered the `ef` best when seen; then it waited in the queue, pushed out later or not), with `kept_by(i)` and
  `stopped_by(i, expanded)`, the candidate that ended a search. So the queue's contents at any step, and the
  candidate a stopping rule that never fired is judged against, come from the trace directly. Nothing else changes.
- `siann._reference` computes inner products with `matmul` and L2 as summed squared differences, as NumPy's users
  do (siann's CPU search stands in for that), in place of `einsum`; `siann._reference.distances_einsum` computes them
  without any BLAS, the cross-check for a disagreement on summed products, since BLAS libraries have had faults
  (OpenBLAS's AVX-512 kernels in its Windows builds). The CPU coverage's failure report names it.

## 4.3.0

- **For existing users, nothing changes unless asked:** every search, file and default is 4.2.0's; tracing is a new
  argument and a new class. One exception, in speed only: on x86-64 CPUs with AVX-512, the Windows wheel's OpenBLAS
  now runs its AVX2 kernels (below); results are the same up to rounding.
- **Fixed: a crash of the Windows wheel on CPUs with AVX-512** (4.2.0 and earlier). OpenBLAS's AVX-512 kernels crashed
  exact search (L2, inner product, cosine) with several queries at large dimensions on every AVX-512 CPU tried (Intel
  Xeon, AMD Zen 4 and 5), and passed with its AVX2 kernels on the same machines. They are left out of the Windows
  wheel, which runs OpenBLAS's Haswell or Zen kernels on every CPU. The Linux wheel was not affected (on the same kinds
  of CPU its AVX-512 kernels ran every case correctly) and keeps them.
- **A graph search's trace:** `graph_stats(..., trace=True)` records every vector each query computed the distance of,
  in order, with its distance, the hop during which it was seen and the vector whose expansion reached it
  (`GraphStats.trace`, a `GraphTrace`, exported). The trace holds the search's whole state at every step, and
  `GraphTrace`'s methods rebuild it (the distances so far, the k nearest, whether a hop changed them), so a stopping
  rule can be replayed from one trace of the search without a rule, at any setting: a testbed for termination rules
  on any graph siann searches, at the engine's speed. CPU only. Off by default, at no cost.
- **The checks behind every release go further** (DEVELOPMENT): CI builds siann with OpenBLAS, as the release builds
  its Linux and Windows wheels, so its CPU coverage checks the BLAS paths against siann's NumPy reference; a GPU's
  float16 IVF lists are held to NumPy's exact search over the rounded vectors, and Apple's GPU graph search to the
  reference run from its own starting nodes (the same vectors and expansions, query for query); Apple's Metal kernels
  join NVIDIA's in the record of kernels verified on a real GPU, which a test holds every kernel on main to.

## 4.2.0

- **For existing users, nothing changes unless asked:** every search, file and default is 4.1.0's; the new features
  below are new arguments and a new function. The IVF build's device name "gpu" still works.
- **FAISS's HNSW graphs built by L1 or L-infinity** are read (`Index.from_hnsw(..., "l1")`) and written (`to_hnsw`),
  as L2 and inner-product ones were: an L1 graph FAISS built on a CPU is searched by siann on the CPU, on Apple's GPU
  or on an NVIDIA GPU, with the early-termination rules, where cuVS has no L1 graph search. siann's search of such a
  graph finds exactly what FAISS's own search finds at the same width, and FAISS reads and searches the files siann
  writes.
- **`siann.convert` carries a graph between FAISS's and cuVS's formats without building an index** (no recall target,
  no calibration), optionally pruned (`graph_degree=`), its ids and an HNSW graph's upper layers kept where the target
  holds them; also from the command line, `python -m siann convert SOURCE TARGET`.
- **float16, int8 and uint8 vectors in the graph files** (`dtype=` on `convert`, `Index.to_hnsw` and
  `Index.to_cagra`): float16 in FAISS's `IndexHNSWCagra` (which `Index.from_hnsw` now reads too) and in cuVS's files
  (named as cuVS names half), rounded; int8 and uint8 in cuVS's, written only where every coordinate is an integer in
  range, so exactly.
- **`index.stop["ef_alone"]`:** the width calibration found reaching the recall target without a rule. Where a rule
  is kept, the CPU searches at the rule's cap, so `search(..., stop="none")` alone searches wider than the target
  needs; `stop="none", ef=index.stop["ef_alone"]` is the search as calibrated without a rule, the comparison at the
  same recall. The quickstart gains an end-to-end example on NYTimes-256: an HNSW graph FAISS built, imported and
  tuned by siann (Adaptive Beam Search kept), searched on the CPU and the GPU against the width alone.
- **On NVIDIA, exact search sizes its GPU calls from the memory free at each call,** as well as from the GPU's size:
  a GPU another process shares gets smaller calls rather than an out-of-memory error. Results are unchanged.
- **The IVF build's name for Apple's GPU through MLX is "mlx"** (`device=` of `siann.kmeans.kmeans`,
  `siann.ivf_build.nearest` and `build_lists`), matching the MLX modules' names; "gpu", the former name, is still
  accepted.
- **NVIDIA GPUs on Windows are named as not supported** (PLATFORMS): siann's NVIDIA kernels are Triton's, which
  publishes no Windows wheels. Windows is supported on its CPU.
- **Every platform's kernels are checked against one reference** (DEVELOPMENT): siann's search methods in plain NumPy
  (`siann._reference`, internal), which siann's CPU search matches query for query; each machine's CPU is held to it
  and each GPU to its own machine's CPU (Apple's, NVIDIA's), by one script with a backend per platform
  (`benchmarks/kernel_coverage.py`). The CPU's BLAS paths are checked so on macOS (Accelerate) and Linux x86-64
  (OpenBLAS); on Linux ARM and Windows by the release's smoke tests of their wheels (a BLAS linked, exact search
  against NumPy), the coverage there having run siann's own kernels.

## 4.1.0

- **The library's code is 4.0.1's.** What changes is how the package is made and described.
- **The macOS wheel is built on the maintainer's Mac** (Apple silicon, macOS 11 or later, abi3, as before), from a
  clean copy of the released commit, and smoke-tested there on Python 3.12 and 3.14; the release checks it was built
  from the commit released before publishing anything (`scripts/local_wheel.py`). GitHub's macOS runners, which failed
  to start a release's job twice in a row, are no longer in the release's path.
- **Building from source uses the Rust toolchain siann is built and tested with:** the source distribution now
  carries `rust-toolchain.toml`, so a toolchain installed with rustup switches to Rust 1.100.0 for the build
  (DEVELOPMENT.md, "Building from source").
- **PLATFORMS.md lists each platform's support:** macOS on Apple silicon, Linux on x86-64 and ARM, and Windows on x86-64
  supported and tested; Google Cloud TPU VMs experimental; AMD GPUs on Linux (PyTorch's ROCm builds) possible in
  principle but untested.
- **PLATFORMS.md states the versions siann supports** (Python 3.13, with 3.12 and 3.14 for the wheels' basic
  functions; PyTorch 2.14.1 with Triton 3.8.0; NumPy, MLX, JAX, TorchTPU, cuVS and Rust) beside the versions installing
  siann accepts, newer ones untested, and why: Python 3.13 with PyTorch 2.14.1 is the newest combination its NVIDIA GPU
  code supports (PyTorch 2.15 needs Triton 3.9, which has no wheel for Python 3.13 on Linux). Written from the files
  that set the versions (`scripts/tested_versions.py`), so it cannot drift.
- **Releases:** the crate is checked as crates.io would (`cargo publish --dry-run`) before anything is published; a
  rehearsal takes its development number from the maintainer, so the macOS wheel built on the Mac and the wheels built
  by GitHub share a version.

## 4.0.1

- **Nothing changes for users:** the library's code is 4.0.0's. This release carries the tooling around it.
- **Releases test each commit once:** a release, or a rehearsal of one, skips the tests when CI or a rehearsal
  already passed them on the same code, waiting for the commit's CI run if it is still going
  (`scripts/ci_runs.py`); a CI or release run that fails only because GitHub gave jobs no runner is retried once
  (`retry.yml`); a release that reached PyPI but not crates.io can publish its crate alone (`crate_tag`).
- **GPU session notebooks use both of Kaggle's GPUs:** steps run side by side, one per GPU, and a script's units can
  be shared over them (`benchmarks/notebook_run.py`, `benchmarks/shares.py`); every notebook ends with a resume cell
  and a summary, and writes each step's output to a log file as well.
- **Every Triton kernel is checked at real size** and at dimensions off the kernels' tiles (1 to 960), against the
  CPU search, in the NVIDIA correctness notebook (`benchmarks/triton_coverage.py`), whose record now requires it; CI
  runs a unit of each kind through Triton's interpreter.
- **Checks:** American spelling across the repository (`scripts/spelling.py`); a test writing a shell-script stand-in
  must skip on Windows.

## 4.0.0

- **What breaks (hence 4.0.0):** Patience in Proximity is no longer a rule of its own: it is Terminus at depth 10
  (below). `stop="pip"` is now `stop="terminus"`, and `index.stop["rule"]` reads "terminus" where it read "pip". The
  Rust crate's `Index::graph_rules` returns `graph::Rules` (its `terminus` field in place of `patience`), and
  `graph::Graph::set_terminus` replaces `set_patience`. `stop={"patience": p}` is unchanged in meaning (Terminus at
  depth 10), and indexes saved by 3.3 load and search as they were saved.
- **What breaks for mlxvs users: the mlxvs plug-in is removed.** `graph_builder="mlxvs"` and
  `graph_search="mlxvs"` are refused with the reason, the `siann[mlxvs]` extra is gone, and `Index.from_cagra` and
  `siann.read_cagra` read cuVS's files alone (not mlxvs's safetensors files). siann's own builder and Metal search
  build and search graphs on Apple's GPU; cuVS stays the plug-in for NVIDIA GPUs. Indexes saved before 4.0.0 that
  chose mlxvs, or whose graph mlxvs built, still load, with siann's own code in its place (the plan says so).
- **NVIDIA's graph search works at any dimension on current Triton:** the Triton graph kernel faulted on a T4 under
  Triton 3.8 (PyTorch 2.14) where the dimension is not a multiple of 32 (GloVe-100), and now reads its vectors padded
  with zeros to one (no distance changes), the padded copy kept on the GPU once (GloVe-100: 1.28 times its vectors'
  memory there). Verified on a T4 at GloVe-100 and SIFT1M, every width against the CPU search.
- **`siann[torch]` asks for PyTorch 2.14.1 or newer** (it asked for 2.15.0): the newest PyTorch that installs with
  its Triton on Python 3.13 on Linux (PyTorch 2.15 needs Triton 3.9, which has no Python 3.13 wheel), as Kaggle's
  NVIDIA images run; siann's tests pass on it on the Mac (MPS) and on an NVIDIA T4. Older PyTorch is not enough on the
  Mac: on 2.11 siann's MPS kernels return wrong neighbors.
- **Terminus** (Lu, Cidon and Freedman, MLSys 2026) **in place of Patience in Proximity:** a search stops after a
  number of expansions in a row that changed nothing among the nearest found down to a rank, its depth
  (`stop={"patience": ..., "depth": ...}`; `index.stop` gives both). At depth 10 it is Patience in Proximity.
  Calibration tunes the depth (10, 16, 32 or 64) with the patience; in the CAGRA study a deeper depth computed 11-18%
  fewer distances than depth 10 on GloVe-100 and NYTimes-256. With `stop="auto"` Terminus is tuned only where
  Adaptive Beam Search saves too little to be kept, or cannot apply (the inner product): where Adaptive Beam Search
  paid, Terminus never did better, and tuning it would only cost calibration time. Where it is tuned, each depth's
  patience is found within the shallower depth's (the same settings for fewer calibration searches). Terminus's own decaying weights apply where given
  (`"tau"`, `"beta"`, `"epsilon"`), never tried by calibration: they did no better than the depth there. The Rust
  search matches the CAGRA study's offline copy on every query, at depth 10 (Patience in Proximity as 3.3 searched
  it), deeper, and with decaying weights.
- **What changes for builds with a plug-in installed: siann's builder builds by default** (`graph_builder="auto"`),
  whatever is installed, so that the same call gives the same graph on every machine; cuVS builds only where named
  (`graph_builder="cuvs"`), as before faster. It had built wherever installed for the GPU
  backend.
- **What changes for new graphs: 64 links per vector by default** (it was 32), as cuVS's; `graph_degree=` sets
  16, 32, 64 or 128, each vector's links pruned from twice as many nearest. Against 32, 64 searched 1.1-1.3 times as
  fast on SIFT1M, GloVe-100 and NYTimes-256 on the CPU (1.5 times on GloVe-100 on Apple's GPU), at a calibrated width
  with room where 32 needed nearly the widest search, and built in 0.95-1.47 times the time with 0-18% more peak
  memory and 11-49% larger saved files (`degree_cost.py`); on an NVIDIA T4, 1.09-1.15 times as fast in single queries
  and batches of 100, level at 1,000, 0.96-0.97 times at 4,000, built in about twice the time (`nvidia_degree_rules.py`). A graph is saved, loaded and served from Rust at its
  degree, and rebuilds keep it (indexes saved before 4.0.0 keep 32). siann's GPU searches take each degree (Apple's
  Metal search expands a node's links 32 at a time).
- **What changes for imported graphs: `Index.from_cagra` keeps a graph's links as built** where their number is one
  of siann's degrees (cuVS's default 64 stays 64; it was pruned to 32), else prunes to the largest below it;
  `graph_degree=32` prunes as before.
- **Apple's GPU searches graphs at any width and dimension:** a search wider than threadgroup memory holds (more than
  512 at 1,536 dimensions, any at more than about 4,800) runs the same kernel with its candidates in device memory,
  finding the same neighbors, where the GPU search had been held to the narrower width and left out where that fell
  short of the recall target.
- **`index.calibrate(queries)` recalibrates the graph too:** its search widths and early-termination rule, as at
  the build (`stop` as given there), as TUNING said it did; it had recalibrated only the IVF's nprobe.
- **A merge recalibrates a grown graph's width with the width alone:** it had calibrated it under the rule kept
  before, whose early stops could leave no width reaching the target, so that after `add()` an index with a kept
  rule could end up "kept below the target" at the widest search.
- **HNSW graphs on the GPU:** siann's Metal and Triton searches take an HNSW graph's layer 0 from spread starting
  nodes, as they take a CAGRA graph, its links padded with empty slots to one of the GPU's degrees (FAISS's default
  24 links become 32; the padding changes nothing found), width and rules calibrated on the GPU; the CPU's search
  still descends the upper layers. Before, such a graph was searched on the CPU alone. Any graph of up to 128 links
  now has a GPU search (a CAGRA graph imported with fewer than 16 links was on the CPU alone too).
- **A rule's setting is kept only where it reaches the target on each half of the calibration sample too**
  (alternate queries; within a half's standard error of the target, or of the width alone where the width alone
  falls short there), not only on the whole sample, so that a rule's recall on other queries stays with the width
  alone's: Terminus on Music-100 had kept a patience reaching 0.9434 on held-out queries against the width alone's
  0.9504; now 0.9466 (`rules_calibration_check.py`). A rule may now be kept looser than before, saving a little less.
- **The early-termination rules on the GPU:** siann's Metal (Apple) and Triton (NVIDIA) searches apply Adaptive
  Beam Search and Terminus as the CPU's search does (from the same starts and width, the same neighbors in the same
  expansions, query for query), with settings calibration tunes on the GPU (it starts from as many vectors as its width, so the settings
  that pay can differ from the CPU's), at the GPU's own width (a wider cap, as the CPU's, cost more on the GPU than
  the rule saved), on work counted alike by both GPU searches, so that every GPU keeps the same rules for the same
  data (on Apple's M3 Max, GloVe-100: 1.00-1.17 times as fast as the width alone, at its recall); `index.stop["gpu"]` gives them, the plan states them, and `search(...,
  stop=..., device="gpu")` sets a search's own. Indexes saved before search on the GPU as they did, without rules.
- **`entries="cuvs"`: searches from cuVS's starting nodes,** on `siann.Index` and `Index.from_cagra`: siann's CPU,
  Metal and Triton searches start every query from the nodes NVIDIA cuVS's CAGRA search starts from (its single-CTA
  search with its default seeding: round32(width) + the degree nodes, xorshift64(i ^ 0x128394) mod n), for
  comparisons with cuVS from the same starts; saved with the index and served from Rust. The default, `"spread"`,
  is unchanged.
- **The imports take `require_recall=`** as `siann.Index` does: `Index.from_cagra` and `Index.from_hnsw` with
  `require_recall=False` keep a graph that falls short of the target, at its widest search, with the recall it
  reached (`index.graph_recall`); they refused it, as they still do by default.
- **`Index.from_cagra(..., graph_degree=)` refuses a degree above the graph's links** (an import can prune, never add
  links); it had kept the graph's own degree without saying so.
- **`siann.read_cagra` gives cuVS's source indices** (`CagraGraph.ids`, int64) where the file has them.
- **The Rust crate's rules in its documented API:** `Rules`, `Stop`, `Terminus` and `Decay` (with `STOP_K` and
  `TERMINUS_DEPTH`) at the crate's root, where `Index::graph_rules` returns them, and
  `Index::search_with_rules(queries, k, method, rules)` searching by other rules than the index keeps (Python's
  `search(stop=...)`); before, they were in a module the docs leave out.
- **`index.to_cagra(path, version=6)`: a graph written to cuVS's CAGRA format,** any graph as it is (an HNSW graph's
  upper layers left out), the vectors included, the ids as source indices, in cuVS's format 6, 5 or 4 (each cuVS
  reads its own alone); format 5 byte for byte as cuVS 26.06 writes it, format 6 as cuVS 26.12 does, and cuVS 26.12 reads
  siann's format-6 files with every link and the ids (PLUGINS, "Carrying graphs between libraries").
- **`index.to_hnsw(path)`: a graph written to FAISS's format,** for FAISS to search: a CAGRA graph (siann's or cuVS's)
  as FAISS's `IndexHNSWCagra` (FAISS 1.9 on, its bottom layer alone), an HNSW graph imported from FAISS as an
  `IndexHNSWFlat` with its upper layers; float32 vectors, L2 or inner product (cosine as inner product over the
  normalized vectors), ids in an `IndexIDMap`, siann's calibrated width as `efSearch` (PLUGINS, "Carrying graphs
  between libraries").
- **`Index.from_cagra` reads files from current cuVS releases:** cuVS writes format 6 from 26.08 (each cuVS reads its
  own format alone); siann read format 5 only (cuVS 25.12-26.06), so files from cuVS 26.08 on were refused. It now
  reads formats 4 to 6 (cuVS 25.08-26.12), and reads format 5's and 6's trailing flags as the bitmask they are: a
  file with source indices but no vectors was misread as holding vectors. Source indices become the index's ids.
- **`Index.from_hnsw` reads FAISS's `IndexHNSWCagra` and `IndexIDMap`:** an `IndexHNSWCagra` at float32 (FAISS 1.9 on),
  which siann refused as compressed, searched from its bottom layer alone where `base_level_only` says so (as FAISS
  searches it); an HNSW index inside an `IndexIDMap`, whose ids the index keeps.
- **`Index.from_hnsw` reads FAISS's files without FAISS:** siann reads FAISS's file format itself, so a file
  `faiss.write_index` wrote needs no FAISS installed (tested on files FAISS 1.7.4, 1.10.0 and 1.16.0 wrote, and
  against FAISS's own reading of them); an index passed in memory is still read through FAISS. Reading, loading and
  searching start no OpenMP runtime. The plan names FAISS's version only for an index passed in memory (a file does
  not record it). The tests read small committed FAISS files (`python/tests/faiss_files`, written by
  `benchmarks/faiss_export.py`), and FAISS left the test dependencies.
- **`Index.from_hnsw(..., graph_degree=)` prunes an HNSW graph's bottom layer** to fewer links per vector (16, 32 or 64),
  as `Index.from_cagra` prunes cuVS's graphs (the upper layers are then left out, and the search starts from siann's
  entry vectors); asking for more links than the layer has is refused. A graph carried from FAISS to cuVS
  (`from_hnsw` then `to_cagra`) or back (`from_cagra` then `to_hnsw`) is tested end to end (PLUGINS, "Converting
  between FAISS and cuVS").
- **Apple-only modules renamed for what they run on:** `siann.ivf_gpu` is `siann.ivf_mlx`, `siann.exact`
  `siann.exact_mlx` and `siann.knn_kernels` `siann.mlx_kernels` (internal modules, not in `siann`'s exports; code
  importing them directly needs the new names).

## 3.3.0

- **What changes for existing indexes:** with `stop="auto"`, the default, a graph index built or recalibrated now may
  stop its CPU searches early by Adaptive Beam Search or Patience in Proximity where it did not before: a rule is
  kept from 10% fewer distances where the search reads float rows (25% before, and still 25% where it reads bytes),
  and Patience in Proximity is tried beside Adaptive Beam Search. Neighbors stay at the recall target; `stop="none"`
  keeps the width alone. Saved indexes load and search as they were saved.
- **HNSW graphs FAISS built, searched by siann: `siann.Index.from_hnsw(index_or_file, metric, recall)`.** A
  `faiss.IndexHNSWFlat` (L2 or inner product) becomes a graph index: each query descends HNSW's upper layers
  greedily, as HNSW does, and siann's search runs on layer 0 from there, over its links as built (2M per vector),
  calibrated to the target, with the early-termination rules FAISS's search does not have. At the same width it
  finds, up to ties and rounding, what FAISS's search finds. Saved and loaded with its upper layers, served from
  Rust, grown by `add()`; CPU only (the GPU does not search it). FAISS is needed only to read the graph.
- **The early-termination rule, read and set per search:** `index.stop` gives what calibration kept (the rule,
  gamma, patience, the width it caps), and `search(..., stop=...)` and `graph_stats(..., stop=...)` apply another
  for one search ("none", or the rules' settings), so one graph can be studied under any rule without a rebuild.
  The Rust crate's `Index::graph_rules` reads the kept rule. `Index.from_cagra` takes `stop=` and `tune=`, and
  `Index.from_hnsw` `tune=`, as `siann.Index` does.
- **`Index.GRAPH_LINES` is private** (`_GRAPH_LINES`): an internal list that had no underscore.
- **The Rust crate's `Index::load` applies the saved early-termination rules** (a saved index's Adaptive Beam Search
  and Patience in Proximity); before, a Rust service searched such an index by its width alone.

- **Patience in Proximity in the CPU graph search, beside Adaptive Beam Search.** A search can stop after p
  expansions in a row that left the 10 nearest found unchanged (Teofili and Lin's rule, counted per expansion); it needs
  no distance, so the inner product can have it too. Calibration tries Adaptive Beam Search and Patience in Proximity,
  each tuned to the recall target, and keeps the one of fewest distances where it saves at least 10% of them, or 25%
  where the search reads bytes, whose distances are cheap (Adaptive Beam Search was kept from 25% on every graph
  before); the new `Index(stop=...)` (`"auto"`, the default, `"abs"`, `"pip"`, `"both"` for the two together, or
  `"none"`) names a rule instead.
  The plan says what was tried and kept, and the saved index keeps it; files saved before load as they were.
  `stop={"gamma": ..., "patience": ...}` (either key or both) keeps those settings as given, whatever recall they
  reach (the plan states it). With `tune=True` or `index.tune()`, `"auto"` times each rule that reaches the target
  against the width alone and keeps one only where it is measurably faster on this machine.
- **Adaptive Beam Search no longer queues candidates beyond its bound** (they would stop the search when reached), as
  its authors recommend: the same results, distances and expansions, a smaller queue.
- **Two more benchmark datasets:** NYTimes-256 (article vectors, cosine; its zero vectors left out) and GIST-960
  (image descriptors, L2; 2,000 base vectors held out as queries, its file having only 1,000), in
  `benchmarks/datasets.py` and DATASETS.md, and in `mac_faiss.py`'s comparison.
- `index.plan` names the graph search's stop on distance Adaptive Beam Search, its authors' name for it (it said
  "a distance rule"), and says it "saved none of the distances" where its saving rounds to zero (it said "-0%"),
  and how many more it computed where it cost more.

## 3.2.1

- **The TPU backend runs on a TPU.** In 3.2.0 its first search failed on a real TPU: TorchTPU evaluates the
  kernel's type annotations, which siann wrote as strings naming JAX, imported only where it is used (`NameError:
  name 'jax' is not defined`). The annotations are now the types themselves, and a test resolves them as TorchTPU
  does. Checked on a TPU v5e (Colab): exact search there finds the CPU's neighbors by L2, cosine and inner product, and
  every other check of `benchmarks/tpu_backend_check.py` passes ([BACKENDS](BACKENDS.md#pytorch-tpu)).
- **The TPU backend is no longer experimental:** it passes every check on a real TPU. It relies on TorchTPU, whose
  `jax_op` (which runs siann's kernel from PyTorch) is itself experimental and may change; BACKENDS says so.
- `index.plan` says "1 query per batch", not "1 queries".

## 3.2.0

- **An experimental TPU backend.** With `backend="torch"` on a Google Cloud TPU (TorchTPU, `pip install
  "siann[tpu]"`), exact search runs on the TPU by L2, cosine and inner product, for k up to 128, through siann's
  kernel in Pallas (JAX's kernel language), which PyTorch calls through TorchTPU's `jax_op`: full float32
  precision, the neighbors the CPU finds, and no distance matrix in memory. The kernel searched a million vectors
  2.5 times as fast as PyTorch's own exact search on a TPU v5e. Approximate search and building stay on the CPU,
  and `index.plan` says so. Checked in CI on an emulated TPU (PyTorch's CPU device, the kernel interpreted); not
  yet run on a TPU itself ([BACKENDS](BACKENDS.md#pytorch-tpu)).
- **`siann.read_cagra(path)` reads a CAGRA graph built elsewhere as it was built** (`siann.CagraGraph`): a file
  cuVS or mlxvs saved, every link kept (cuVS's default 64; `Index.from_cagra` prunes them to siann's 32), with its
  metric, dimensions and the vectors where the file holds them, on any machine and without cuVS or MLX. With
  `from_cagra`, `graph_stats` and siann's own graph build, it makes siann a test-bed for studying CAGRA graphs, and
  trying ideas for searching them, away from NVIDIA hardware ([PLUGINS](PLUGINS.md#graphs-built-elsewhere)).
- **siann's NVIDIA code is chosen by an explicit test** (CUDA, or PyTorch's CPU device under Triton's interpreter,
  as CI runs it), where it was "any PyTorch device but Apple's": another device is never taken for NVIDIA.

## 3.1.0

- **The CPU graph search stops on distance where that pays.** Before it expands a candidate more than (1 + gamma)
  times as far as the 10th nearest found so far (the k-th for k above 10), its width then a cap of 1.5 times the
  calibrated one. Calibration tunes gamma to the recall target and keeps the rule where it saves at least 25% of
  the distances; the saved index keeps the choice, and the plan says what was decided. GloVe-100 searches 1.50
  times as fast at recall 0.95 (36% fewer distances); SIFT1M saves too little and searches as before. Never for
  the inner product; files saved before load without it.
- **On a Mac, high-dimensional graphs build on the GPU by default.** The graph build's scan for each vector's
  nearest (`graph_knn_scan="auto"`, untuned) now runs on an Apple GPU from 768 dimensions, where it overtakes the
  CPU's through BLAS: DBpedia's graph (1,536 dimensions) builds 3.3 times as fast on an M3 Max. Below 768 the CPU's
  scan stays the default. PyTorch on a Mac now keeps the CPU's scans at every dimension, as was intended (the GPU
  scan by default is for NVIDIA). `tune=True` times the scans, as before.

## 3.0.0

Changes of API, which make this release 3.0.0:

- **`graph_search=` names the one search that serves the graph on the GPU,** `"siann"` (the default), `"cuvs"` or
  `"mlxvs"`; its `"auto"` is removed, and with it the `"gpu-plugin-graph"` path. `"auto"` calibrated a plug-in's
  search beside siann's at every build, though siann's default routes never took it (only `index.tune()` could):
  a calibration untuned builds paid for and never used. A plug-in installed still builds the graph by default
  (`graph_builder="auto"`, for its faster builds), and siann's search serves it; `graph_search="cuvs"` or
  `"mlxvs"` makes the plug-in's search the GPU graph search, routed like siann's. A file saved with "auto" loads
  with siann's search. To compare the two searches, build one index with each.
- **`index.tune()` is how siann measures a machine, for every index; `siann.tune`, `siann.Profile`,
  `siann.DEFAULT_PROFILE`, `siann.use_profile` and the `profile=` argument (of `Index`, `Index.load` and
  `Index.from_cagra`) are removed,** with `Index.profile`. Exact search's device, the batch size from which it runs
  on the GPU, is siann's default for the metric (the same thresholds the default profile held) until
  `index.tune()` on the exact index measures it, as it measures an approximate index's routes; a saved index keeps
  it. A profile measured exact search's devices apart from any index and applied by hand, or to every index in the
  process (`use_profile`), and could hold approximate search's thresholds too, in place of an index's own routes.
  Instead of `siann.tune(xb)` and `profile=`, call `index.tune()`; a file saved with a measured profile keeps its
  threshold for the index's metric.
- **`storage="float16"` is removed:** the CPU's lists are float32 or bytes, and the GPU's float16 lists are its own
  choice, so it built the same index as "float32".
- **`kind="graph"` keeps every batch on the graph** where the GPU cannot search it (no GPU, or its graph search left
  out below the target): batches of 2 queries and more went to the GPU's IVF, a different method from the one asked
  for (recall 0.96 from the IVF where the graph reached 0.28: the quickstart notebook's kept graph). They now go to
  the graph on the CPU, and the plan says so.
- **`index.graph_recall` is a dict, by device,** `{"cpu": ..., "gpu": ...}` (the GPU's where its search ran), and
  `index.graph_recalls` is removed: with one GPU graph search, the two said the same. A file saved before keeps
  its recalls, its GPU searches' under "gpu".
- **`gpu=` is no longer refused with a message naming `backend=`,** its name since 1.0; it is an unknown argument
  like any other.
- **The Rust crate's `blas::THREADED` and `blas::products`, deprecated in 2.4.0 and 2.3.1, are removed;** use
  `blas::products_threaded`.
- **A saved index loads as it was saved, on any machine, and `Index.load`'s `remeasure=` is removed** (the change
  of API that makes this release 3.0.0). An index loaded on another machine took siann's default routes and this
  process's profile, unless `remeasure=True` measured them there or `remeasure=False` kept them; what loading did
  without the flag had changed in 2.5.0 too. Now a loaded index keeps everything it was saved with: the data's
  decisions, as before, and the machine's (its routes, the CPU's choices `index.tune()` measured, its profile),
  which decide only how each search runs, never what it finds. The plan names the machine they were measured on,
  and where it is not this one, `index.tune()` measures this one, as `remeasure=True` did; drop `remeasure=False`.
  The Rust crate already took a file's routes as saved.

- **A single query split into more pieces than threads.** A single query on the IVF's split path (`cpu-split`) was
  cut into one run of its probed lists per thread (4); the lists differ in size, so threads waited on the longest.
  It is now cut into 16 pieces on the same 4 threads (`ivf::SPLIT_TASKS`): single SIFT1M and Music-100 queries at
  recall 0.95 and 0.99 took 0.60-0.81 of the time on 4 Linux ARM CPUs, and 1.00-1.08 on an M3 Max
  (`benchmarks/cpu_constants.py`, `cpu_constants_split.txt`).
- **Exact search through the BLAS from 16 queries on macOS, 24 on x86-64, and 1 on other processors**
  (`products::BLAS_FROM`, was 10 on macOS and 1 elsewhere), where the BLAS overtook siann's kernel: on an M3 Max at
  16 (SIFT1M) and 24 (Music-100) queries, where at 10-12 it had been 1.4-2.5 times slower
  (`benchmarks/cpu_constants.py`, `cpu_constants_blas_from.txt`); on GitHub's x86-64 runner at about 24, where at
  2-16 it had been 1.1-2.7 times slower; on its ARM runner from one query
  (`cpu_constants_blas_from_runners.txt`).
- **`tune()` measures the CPU's choices on this machine.** Before routing, `index.tune()` (and `tune=True`) times
  the threads and pieces a split single query takes and the batch size from which exact search goes through the
  BLAS, interleaved on the index's queries, a default kept unless another value is at least 10% faster; the plan
  says what was measured, and a saved index keeps the values on the machine that measured them. An exact index's
  `tune()`, refused before, measures the BLAS's batch size. Each index keeps its own values (the Rust crate's
  `Index::cpu_choices`).
- **One thread per performance core on a Mac with two kinds of cores.** With one per core (16 on an M3 Max, 4 of
  them efficiency cores), routing's measurement left some of siann's threads on the efficiency cores, and exact
  search through Accelerate about 30% slower at 8 queries for the rest of the process; the Python package now
  takes one thread per performance core there, unless `RAYON_NUM_THREADS` is set
  (`benchmarks/threads_efficiency_cores.py`, `threads_efficiency_cores.txt`).
- **Exact search through the BLAS keeps its products buffer per thread,** across calls, rather than a fresh one
  for every block of every call, which left it far slower after other allocations had been freed (routing's
  measurement), even on the performance cores alone.

## 2.5.2

- **A GPU call that macOS stops for running too long is computed again.** On a slow GPU (GitHub's macOS runner) a
  call can still run past macOS's limit. MLX reports such a call not from the call itself but from the next GPU
  command or synchronization, so each call of at least 0.1 s is now followed by a synchronization, which charges
  the error to the call that caused it (shorter calls go without: a synchronization costs about 30 us, 8% of a
  small search's call on an M3 Max, `benchmarks/settle_cost.py`, `settle_cost.txt`). That call is computed again in calls sized by its own measured rate (about half a second
  each), and no later call of its kind and width band is larger. There is one retry: after a few timeouts macOS
  stops running the process's GPU work at all ("Ignored (for causing prior/excessive GPU errors)"), so a second
  timeout is raised, as before. On the runner a 13-second call of 10,000 queries timed out, was computed again in
  calls of at most 382, gave the same results, and later searches ran (`benchmarks/gpu_timeout_check.py`,
  `gpu_timeout_check.txt`). A process whose GPU work macOS has stopped is not recovered.

## 2.5.1

- **GPU searches sized by the rate at their own width.** A GPU search is split into calls that each fit in about
  half a second (macOS ends a GPU command that runs several seconds), sized by the fastest rate measured for that
  kind of search. The rate was shared across widths, but a search's work per unit of width grows with the width
  (siann's graph on an M3 Max's GPU: 18-21 ns per query per unit at widths 64-128, 28-51 at 512-1,024:
  `benchmarks/gpu_width_cost.py`, `gpu_width_cost.txt`), and
  calibration measures small widths first: calls at large widths were sized too large, and on a slower GPU one
  such call, while a growing index recalibrated its graph, ran past macOS's limit and failed (GitHub's macOS
  runner, 2.5.0's release tests). Rates are now kept per power-of-two band of the width (the graph's search, the
  IVF's nprobe), each band's first call small; the graph's, the IVF's and cuVS's GPU searches alike.

## 2.5.0

- **Construction calibrates; routing takes siann's defaults unless tuned.** Measured at every build, routing (which
  path and device each batch size takes) varied from build to build, cost seconds per build, and put siann's
  build times against FAISS's and cuVS's, which time nothing, on another footing. An index now routes by
  defaults, rules from facts about the index and the device (single queries and small batches to the CPU, large
  batches to the GPU, the graph wherever there is one: the Rust crate's `routes::default_table`), the same on every
  build. Calibration, the search widths that meet the recall target, is still done at construction: it counts
  results rather than timing them. `siann.Index(..., tune=True)` measures routing at build, and `index.tune()`
  does so on a built index at any time (after added vectors too); a tuned index keeps its routes through growth
  and on the machine that saved it, and on another takes the defaults unless loaded with `remeasure=True`. The
  graph build's scan (`graph_knn_scan="auto"`) is a rule too, timed with `tune=True`.
- **What the defaults cost.** Scored against the fastest path measured at each batch size (SIFT1M, Music-100,
  GloVe-100 and DBpedia on an M3 Max, SIFT1M and Music-100 on 4 Linux CPUs, SIFT on a T4:
  `benchmarks/route_defaults.py`, `route_defaults.txt`) they are within 1% in most cases. Where a machine favors
  another path they are slower than 2.4.1, which measured routing at every build: Music-100's batches of 8 to
  4,096 queries on 4 Linux CPUs go through the graph at 0.65-0.95 of the IVF's scan through BLAS
  (`routing_2.5.0_linux_defaults.txt`); GloVe-100's IVF at 100 queries on a Mac at 0.58-0.86 of its list-major
  scan; SIFT's at 100 queries on a T4 at 0.84. `tune=True` recovers them.
- **Tuned routing measures better.** It times on the given calibration queries alone, not topped up with base
  vectors, which ranked the paths otherwise (Music-100 on 4 Linux CPUs: from 1,024 queries the list-major scan,
  0.72-0.76 times the scan through BLAS); it times the GPU's paths with the finishing step a search runs after
  them, without which they ran 15% faster than searched; and it starts from the defaults, leaving them only where
  another path is 10% faster (Music-100 on a Mac: the GPU's IVF kept at 128 queries, 0.85 times the CPU graph).
  Tuned, the route was within 1% of the fastest path at every batch size measured, on an M3 Max and on 4 Linux
  CPUs, in each of two builds (`routing_2.5.0_mac_tuned.txt`, `routing_2.5.0_linux_tuned.txt`).
- **Builds take less time:** routing no longer times every path at every build. Music-100's index (IVF and graph,
  recall 0.95, the graph's scan named) built in 17.4-17.6 s on an M3 Max against 2.4.1's 21.7-21.8 s, and in
  49.3 s on 4 Linux CPUs against 55.7-55.8 s; with `tune=True`, as long as 2.4.1's
  (`routing_2.5.0_*_defaults.txt`, `routing_2.5.0_*_tuned.txt`). With `graph_knn_scan="auto"`, the default, the
  graph's scan is chosen by rule too, not timed.
- **`benchmarks/release_compare.py --tune`** builds with `tune=True` (releases before 2.5.0 always measured
  routing). With `--isolate`, give `--queries` enough for many batches per round: with 2,000 queries a batch of 512
  had 4 calls in each fresh process, and the GPU's IVF read 0.56 times its speed.

## 2.4.1

- **The Rust crate published to crates.io.** 2.4.0 reached PyPI, but its crate's lock file still named 2.3.1, and
  crates.io's publish refused a tree it had to change. 2.4.1 is 2.4.0 with the lock file current; CI's Rust jobs
  now build with `--locked`, so a lock file out of date fails CI instead of the release.
- **`benchmarks/release_compare.py` checks routing:** at each batch size, routed search against the fastest path
  pinned there (well below 1: routing chose another path); `--devices all` times the GPU's paths too, as routing
  can choose them, and `--batches` sizes between those routing measures.

## 2.4.0

- **One threading model on every platform: the BLAS is called from siann's own threads, Accelerate too.**
  Accelerate ran threads of its own on macOS, called once for a whole multiply, beside siann's thread pool: the
  one place siann still ran two. Exact search's multiply and its ranking then took turns, each with the other's
  threads idle; called from siann's threads, each thread multiplies a block of the base and ranks it, as on Linux
  and Windows. The macOS-only code paths are gone (the Rust crate's `blas::THREADED`, now deprecated and always
  false). The IVF's coarse step splits its multiply over the threads by the centroids where each thread would get
  only a few queries, by the queries otherwise (`blas::SPLIT_ROWS_FROM`, `blas::products_split_b`).
  Against 2.3.1 on an M3 Max, CPU paths pinned, 2 builds each (`benchmarks/release_compare.py`): exact search
  1.42-1.52 times as fast in batches of 100 (Music-100, SIFT1M) and 1.65-2.01 times in batches of 1,000; the IVF's
  scans through BLAS 0.91-0.94 times in batches of 100 and level from 1,000, timed without exact search beside
  them; the graph and the IVF's other scans level (`release_compare_2.4.0_mac.txt`,
  `release_compare_2.4.0_mac_blas_paths.txt`, `release_compare_2.4.0_mac_graph_ivf.txt`). Routed searches on a
  Mac are level: by default they send these batches to the GPU or the graph. On 4 Linux CPUs every path is level
  (`release_compare_2.4.0_linux.txt`). Exact search now keeps the Mac's cores and matrix units busy at once:
  CPU searches timed just after it in the same process ran 13-19% slower (the IVF's scans and the graph,
  `release_compare_2.4.0_mac.txt`), which a workload mixing large exact batches on the CPU with other CPU
  searches would see.
- **`benchmarks/release_compare.py --paths`** times only the paths named: paths timed in one process affect one
  another.

## 2.3.1

- **The IVF's coarse step uses every thread on Linux and Windows.** Its multiply, through the single-threaded
  OpenBLAS built into those wheels, ran on one thread since 1.0, while NumPy's OpenBLAS had used all of them: on 4
  Linux CPUs, Music-100's IVF searched batches of 100 queries a third slower than with 0.6. Each batch's multiply
  is now split over the threads: the coarse step through BLAS 1.47 times as fast in batches of 100 and 1.60
  times in batches of 1,000 there, routed searches 1.25 and 1.45 times, the same neighbors
  (`release_compare_linux.txt`). macOS is unchanged (Accelerate runs its own threads).
- **Routing times single queries as a stream of searches gets them.** It timed each path's calls back to back,
  which kept idle threads awake, so the IVF split over 4 threads looked as fast as one thread (17,800 against
  18,100 single queries per second on 4 Linux CPUs) but ran at 9,200 against 17,000 when called through
  `Index.search`; routing chose it about half the time. Routing now pauses 50 microseconds between the CPU calls
  it times, as a caller's own work does. On the Mac the routed searches are as fast as before (within 2%).
- **Routing chooses single queries' path more reliably.** The CPU's paths there come within about 10% of one
  another, and 100 queries timed path after path left the choice to chance: on 4 Linux CPUs, Music-100's single
  queries went through an IVF path in 3 builds of 4, at about 16,500 a second against the graph's 17,600-19,000.
  Routing now times them interleaved, over 500 queries, and through the same call `Index.search` makes (it
  timed the IVF's paths without the finishing step, 2-5% of their time, while the graph's cost the same either
  way); and where the index has a graph, the graph is the default for one query, which another path takes over
  only 10% faster (the IVF split over 4 threads, the default before, held single queries on a Mac within that
  margin of the graph, 13% slower). Music-100's single queries: 2.3.1 routed them through the graph in every
  build, on 4 Linux CPUs and on a Mac, 2.3.0 in one build of two on Linux and in neither on a Mac; routed, 2.3.1
  searched them 1.06 and 1.14 times as fast (`benchmarks/release_compare.py`, 2 builds of each release,
  `release_compare_linux.txt`, `release_compare_mac.txt`).
- **The graph build chooses its scan by interleaved timing.** It timed each scan for each vector's nearest once,
  one after another, and took the faster by any margin. Each scan is now timed in several rounds, the order
  reversed every other round, each round on other vectors, and the default (the CPU's scan without BLAS, or the
  GPU's where one is in use) kept unless another is 10% faster (`siann._timing`, deciding through the Rust
  crate's `routes::ranked`, as the route table does). With the coarse step threaded, the scan through BLAS now
  finds SIFT1M's nearest 1.86 times as fast as the one without on 4 Linux CPUs, and the build chose it in 5 calls
  of 5 (`knn_scans.py`, `knn_scans_linux.txt`, `knn_scans_mac.txt`).
- **Exact search's single queries on the CPU no longer do four queries' work.** siann's own kernel (L1 and
  L-infinity everywhere; L2, cosine and inner product below 10 queries on a Mac, and where no BLAS is linked)
  compares queries four at a time, and a single query went through it with three padding queries beside it, each
  with its own top-k. A single query now has a kernel of its own, which sums every distance in the same order,
  so it finds exactly the neighbors it finds in a batch. Single exact queries on SIFT1M, against 2.3.0: by L1
  1.51 times as fast on 4 Linux CPUs and 1.11 times on a Mac, by L-infinity 2.07 and 1.17 times (routed on a
  Mac, with the profile below, 1.32 times); the IVF's list-major scan of a single query 1.21-1.28 times
  (`release_compare_linux.txt`, `release_compare_mac.txt`).
- **Exact search's default profile measured again, with `siann.tune` timing the two devices interleaved.** It
  timed the CPU then the GPU on one repeated batch. On a Mac exact search now stays on the CPU for L2 below 5
  queries (from 2), and for single L1 and L-infinity queries (the GPU before): at one query on SIFT1M the CPU
  searches 230 per second by L2 against the GPU's 150, 237 by L1 against 201 (`exact_routing.py`,
  `exact_routing_2.3.1.txt`). Cosine and inner product stay on the GPU.
- **No PyTorch warning on read-only arrays.** On an NVIDIA GPU, building an IVF or graph index warned once that
  "the given NumPy array is not writable": k-means and the graph's scan give the index's own vectors, read-only
  since 2.1.0, to PyTorch. siann only reads them, and copies them to the GPU; every conversion now goes through
  one function that says so.
- **Rust crate: `blas::products` is deprecated** (it now runs `blas::products_threaded`, the same products). The
  crate's BLAS calls go through `products_threaded`, from any thread, or `products_in_job`, inside one of rayon's
  jobs, which returns an error where the BLAS is single-threaded and the caller is not on one of rayon's threads:
  a multiply on one thread, as the coarse step's was, now fails the tests instead of going unnoticed.
- **`benchmarks/release_compare.py`** times releases against each other on one machine (each from PyPI, or a wheel
  built there, in its own environment): the index's build, and every CPU path and routing at 1, 100 and 1,000
  queries per search, over several builds of each; SIFT by L1 and by L-infinity (indexed for exact search alone)
  for siann's own exact kernel. **`benchmarks/timing.py`'s `interleaved`** is the benchmarks'
  way to compare candidates: every candidate in every round, the order reversed every other round, other inputs
  each round, medians and spreads.
- **DATASETS: what makes data hard to search.** How wide a search each dataset needs for a recall target (siann's
  graph at 0.95: 43 on SIFT1M, 670 on GloVe-100), and why: distances that bunch together, inner product against
  cosine where vector lengths vary, ties under L-infinity; and what to do about it. TUNING's calibration section points
  to it.
- **Comparisons with FAISS are same-device:** the README's and BENCHMARKS' ratios set siann's CPU against FAISS's CPU
  and siann's GPU against FAISS's GPU. They had set each side's fastest against the other's, so a single exact L2
  query on a Mac read 0.85 times as siann's CPU against FAISS's GPU (against FAISS's CPU, 1.66 times; siann's GPU
  against FAISS's, 0.66 times). The same measurements; where FAISS has no counterpart on a device, or it was not
  measured at the same recall, no ratio is given.
- **Every comparison with FAISS measured again** (with 2.3.0; on Linux with 2.3.1) (the README's [How it
  compares](https://github.com/vglazer/siann#how-it-compares)): exact search on a Mac, the T4 on Kaggle (exact
  search, the IVF and the graph against FAISS's GPU IVF, and against cuVS), GitHub's Linux runners and the graph on
  4 Linux CPUs. Exact search on a Mac and the IVF on the T4 stay within 7% of before; the graph gains (on the T4
  1.49-3.31 times FAISS's GPU IVF in batches, 1.12-1.68 times on single queries; on 4 Linux CPUs 0.95-1.49 times
  FAISS's HNSW, from 0.78-1.78). On the T4, exact search by inner product and cosine in batches of 1,000 now
  trails FAISS by 3-4%, and cuVS's search is 15-19% faster than siann's in batches of 1,000 at recall 0.99.

## 2.3.0

- **The CPU graph search starts from fewer entry vectors where that is enough.** Calibration tries about 16 entry
  vectors besides the default 256 and keeps them where they reach the recall target with at least 10% fewer
  distances; the saved index keeps the choice, and the plan says which. At recall 0.95 that searches SIFT1M
  1.07-1.08 times as fast, its first 10,000 vectors 1.16-1.17 times, and Music-100 1.04-1.07 times; a graph of
  separate clusters, and GloVe-100, keep 256. Files saved before start from 256, as they did.
- **Approximate search on a Mac measured again against FAISS's HNSW** with this release: siann now leads in all 24
  cases (4 datasets, 2 recall targets, 3 batch sizes), 1.1-7.3 times, at the same or higher recall
  ([BENCHMARKS](BENCHMARKS.md#approximate-search-on-a-mac-each-librarys-fastest-path)); exact search was not measured again.

## 2.2.0

- **`siann.GraphStats.ef`**: the width `index.graph_stats` searched at (the calibrated one by default), so that
  the hops beyond it (`hops - ef`) can be read without siann's internals. The search makes at least as many hops
  as its width; `GraphStats` documents what the counts measure.
- **`index.graph_stats(xq, k, expanded=True)`** also records the vectors each query's search expanded, in order
  (`GraphStats.expanded`, query i's by `expanded_by(i)`): with the graph's links, the vectors it saw, and so how
  near it came to a true neighbor it missed.

## 2.1.0

### Studying graphs

- **`require_recall=False`** (with `kind="graph"`) keeps a graph whose widest search falls short of the recall
  target, searched at that width; `index.graph_recall` gives the recall@10 it reached, `index.graph_recalls` the
  recall each of the graph's searches reached (the CPU's and each GPU search's), and the saved index keeps both.
- **`graph_knn_scan=`** names the scan siann's graph build finds each vector's nearest with ("cpu", "cpu-blas",
  "gpu"), so that a build repeats exactly on the same machine; "auto", the default, keeps the fastest, timed. The
  plan and the saved index record the scan used.
- **`index.graph_stats(xq, k, ef=)`** runs the graph's CPU search with its work counted (`siann.GraphStats`): per
  query the hops it took and the distances it computed, and per neighbor the hop at which the search first reached
  it, with the neighbors `search(path="cpu-graph")` returns. Ordinary searches do not count, and run as fast.

### Faster, leaner

- **Graph and IVF searches on the CPU rank each query's neighbors on the thread that searched it**, while their
  vectors are in that core's cache, instead of in one pass afterwards, with the same results: on SIFT1M, batches
  of 10-100 queries through the graph take 1.01-1.08 times the bare search's time instead of 1.29-1.33, and
  through the IVF 1.02-1.03 instead of 1.03-1.08 (`benchmarks/results/core_overhead_sift*.txt`, by
  `benchmarks/core_overhead.py` as of commit 86114ae, against the per-structure bindings before they were
  removed).
- **Less memory.** siann's engine reads the index's vectors in place instead of copying them, and a new IVF's
  calibration no longer leaves a second exact-search copy behind: two copies of the vectors fewer, so a CPU IVF
  index over 400,000 vectors of 256 dimensions (0.38 GiB) holds 0.86 GiB after its build, the vectors and the IVF's
  lists. MLX's cache of freed buffers is capped at the GPU budget (4 GiB on a 64 GB Mac) instead of twice it: a
  SIFT1M graph build on the GPU peaks at 7.0 GiB instead of 10.5, at the same speed (`benchmarks/build_memory.py`).
  Once routing has chosen, the GPU copies of the vectors that no batch size routes to are freed (made again if a
  search asks for their path): a DBpedia graph index holds 23.7 GiB after its build instead of 35.2.

### Fixes

- **A merge no longer brings back a GPU graph search left out for falling short of the recall target.**
  The build leaves such a search out, but a merge that recalibrated the graph forgot it, and routing could then
  send large batches to it, below the target. A merge now leaves out the searches that fall short as the build
  does, measures the routes again when that changes which searches are usable, and the plan says so.
- **A merge settles the graph as the build does.** Both make its searches ready through one step: widths
  calibrated, GPU searches short of the target left out, the plan's graph lines written. A graph whose CPU search
  falls short after a merge is kept and reported as kept below the target (`graph_recall`, `graph_recalls`), as
  `require_recall=False` keeps one, where before it was kept without a word; an `add` neither raises nor drops it.
  A graph kept below its target has its usual line in the plan, naming the GPU searches that reach the target.
- **GPU kernels compile promptly at every k.** The GPU's selection and IVF scans keep each thread's best k in
  registers; the Metal compiler unrolled their insertion loop, and above k of about 20 some of them (by metric)
  took minutes and tens of GB of memory to compile. Above k = 16 that loop is no longer unrolled; at 16 and below
  the kernels are unchanged. `benchmarks/check_kernels.py` checks k up to 64, and stops with a traceback where a
  shape runs for more than 5 minutes instead of waiting on the compiler.

### Compatibility

- **One way into the engine.** The package searches only through the engine's `siann::Index` (`siann._cpu.Core`);
  the per-structure bindings `FlatIndex`, `IvfIndex` and `GraphIndex`, which only benchmarks still used, are
  gone, and with them engine options nothing reached: the two-level coarse step, float16 lists on the CPU (the
  GPU's batch path keeps them), and split counts other than 4. The benchmarks call the engine through
  `benchmarks/engine.py`; design probes no document cited were retired (the repository's history keeps them).
- **The array an index is given becomes read-only** where it is a C-contiguous float32 array, which the index
  holds rather than copies: writing to it raises an error instead of changing the index unseen. Pass a copy to
  keep an array writable.

## 2.0.0

### Graphs built elsewhere

- **`siann.Index.from_cagra(path, metric, recall)`** turns a CAGRA graph saved by either plug-in, NVIDIA's cuVS
  (`cuvs.neighbors.cagra.save`, with or without its vectors) or mlxvs (`mlxvs.CagraIndex.save`), into a siann graph
  index, on any machine (the files are read without cuVS or MLX): siann's IVF beside it,
  calibrated to the recall target, every path timed, saved, and served from Rust like any index. A graph of 64 links
  per vector (cuVS's default) is pruned to siann's 32 as siann's own build prunes its candidates; on SIFT the pruned
  graph searches as fast as the 64 links at the same recall. The metric must suit the graph (cosine from an L2,
  inner-product or cosine graph), and vectors passed in are checked against the file's, or against the graph where
  the file has none. See [PLUGINS](PLUGINS.md#graphs-built-elsewhere).

### Graphs that grow

- **A merge extends a graph index's graph instead of rebuilding it,** whoever built the graph: each added vector's
  links are chosen as siann's build chooses them, and the vectors it links to take it into their reverse links. A
  merge of 10,000 vectors takes about 0.4 s on an M3 Max, against 2.4 s for a rebuild at 300,000 vectors and 11-17 s
  at a million; a graph grown by ten merges needs the same search width as a rebuilt one at recall 0.95. The graph is
  rebuilt after removals and when the index re-clusters (it doubled, or its lists grew lopsided). Graphs mlxvs built
  grow by siann's extend too, no longer by mlxvs's: on SIFT the graph grown by siann's searches 1.2-1.4 times as fast
  at recall 0.95, in the same time per merge.

### Fixes

- **Ties on Apple's GPU:** of vectors at equal distances, exact search and the IVF on the GPU now keep those of the
  lower rows, as the CPU does, so the GPU returns the CPU's neighbors where distances tie (vectors appearing more
  than once, as some of SIFT's do). Exact search in batches of 10,000 is about 4% slower for it.
- **Ties in the CPU's coarse step:** of equally near lists, the IVF probes the lower first.
- **cuVS's metric codes:** inner product is code 6 in cuVS's files (siann 1.0 wrote 2, cosine's), in the fallback
  that hands siann's graphs to a cuVS without `cagra.from_graph`.

### Compatibility

- **`kind` is `"graph"` for an index with a graph** (`index.kind`, `plan.kind`, and the Rust crate's `kind()`),
  where 1.0 said `"ivf"`; `"ivf"` now means an IVF without a graph. This is the change that makes this release
  2.0.0. Index files are unchanged: 1.0 reads files 2.0 writes, and the other way round.

## 1.0.0

### One engine, in Rust

- **Every CPU search runs in Rust,** from choosing the path to the final ranking, in one call from Python: the same
  code a Rust service runs through the `siann` crate, with the same results and speed.
- **BLAS built in.** siann's Rust code calls a BLAS (a library of matrix routines) itself: Apple's Accelerate on
  macOS, and a single-threaded OpenBLAS built into the Linux and Windows wheels. NumPy's BLAS plays no part, so the
  advice to import siann before NumPy, and its warning, are gone.
- **Index files are written by Rust,** and routing decisions are made there too.

### Faster

- **CPU graph search** computes distances with vector instructions: single queries 1.27-2.54 times faster (GloVe,
  Music-100, DBpedia), the same neighbors.
- **float16 rows for the CPU graph search from 256 dimensions,** converted by the processor's own instruction (ARM,
  x86-64 F16C): on DBpedia (1,536 dimensions) 1.16 times faster on single queries and 1.55 times in batches of 100,
  recall within 0.0005.
- **Scoring** at the end of every search is 5.3-5.7 times faster at 1,536 dimensions, about 2 times at 128.
- **Index.search's own overhead** drops from about 14 microseconds per call to about 4.

### Overrides

- `search(path=...)` chooses the device and method for one search; `index.paths` lists them. `search(ef=...)` sets
  the graph's search width, as `nprobe=` sets the IVF's.
- The Rust crate takes the same overrides: `Method::Path`, `SearchPath`, `Index::paths`.

### Fixes

- A graph built in a process that had already built another of the same size could come out different from one
  built alone; graphs are now the same either way.
- siann's Metal graph search could not run at 1,536 dimensions at its widest; its width is now held to what the
  GPU's threadgroup memory allows, and a GPU graph search that cannot reach the recall target is left out instead
  of the whole graph.
- `nprobe=` now always keeps a search on the IVF.

### Compatibility

- `gpu=` is now `backend=` (on `siann.Index`, `Index.load` and `siann.tune`): it chooses the framework siann's GPU
  work runs through (`"auto"`, `"mlx"` or `"torch"`), beside `device=`, which chooses where a search runs. The old
  name is refused with a message naming the new one.
- The optional mlxvs plug-in installs as `siann[mlxvs]` (formerly `siann[graph]`): siann builds and searches graphs
  without it.
- Type hints on the public arguments (`ArrayLike` for vectors and ids, `os.PathLike` for paths).
- The Rust crate needs Rust 1.88. `Method`, `SearchPath`, `Neighbors` and `Error` are non-exhaustive, and the
  methods the Python package uses to build an index from its parts are no longer part of the crate's documented
  API.
- Index files from 0.6 load as before.

### Benchmarks

siann against FAISS, every path pinned: on an Apple M3 Max, single queries 1.3-4.7 times FAISS's HNSW at the same
recall (0.96 times on 1,536-dimension embeddings at recall 0.95), large batches on the GPU 2.0-7.6 times; on an
NVIDIA T4, in batches, the IVF 1.8-3.1 times FAISS's GPU IVF and the graph 1.3-3.1 times. See [How it
compares](https://github.com/vglazer/siann#how-it-compares) and
[BENCHMARKS](https://github.com/vglazer/siann/blob/main/BENCHMARKS.md).
