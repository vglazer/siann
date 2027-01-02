# Implementation

*Part of the [siann documentation](README.md#documentation).*

siann answers k-nearest-neighbor queries, exactly or to a recall target. It is fast for two reasons. It
**chooses**: it measures on your data and machine which method, settings and device meet the target fastest for
each batch size, reports what it chose, and chooses again as the index changes. And **each path it chooses
between is fast**, through its own GPU kernels and CPU code laid out for the hardware. This page covers how siann
chooses, the search methods, the kernels, and where FAISS is faster. The measurements are in
[BENCHMARKS](BENCHMARKS.md), and what to do when the defaults do not fit in [TUNING](TUNING.md).

## Why siann is fast

### It chooses

How fast a search can be depends on the data, the metric, the machine, the batch size and the recall wanted.
siann takes the recall target and measures the rest:

| Choice | Made from |
| --- | --- |
| How many lists a query scans (nprobe), how wide a graph search runs | the least that reaches the target on a sample of queries |
| Exact search, the IVF or the graph, on the CPU or the GPU, and which scan, by batch size | every path timed on 1 to 4,096 queries when the index is built: a table of the fastest at each size |
| How the vectors are stored | the data: bytes where lossless; float16 for GPU batches and, from 256 dimensions, for the CPU's graph search |
| Who builds and searches the graph | siann itself, or an optional plug-in where installed and measured faster ([PLUGINS](PLUGINS.md)) |

The choices interact, which is why they are measured together rather than set from rules of thumb: where the CPU
and the GPU cross depends on how many lists a query scans, which depends on the data and the target, and a graph
can win in a band of batch sizes and lose above and below it ([TUNING](TUNING.md#approximate-search-where-each-batch-runs)).
[FAISS](https://github.com/facebookresearch/faiss) leaves these choices to you: you pick the index, its settings
and the device, and its auto-tuning explores one index's parameters on one device.

### Each path is fast

The choice is worth making only if every option is fast. Written with a framework's built-in operations, every
GPU backend is slower than FAISS on the CPU ([BACKENDS](BACKENDS.md#summary)), so siann runs its own code: Metal
kernels on Apple's GPU, Triton kernels on NVIDIA's, a Pallas kernel for exact search on Google's TPUs, and on the
CPU Rust laid out for the vector instructions, with a BLAS for matrix multiplies ([The kernels](#the-kernels)).

## How siann chooses

### Which path a search takes

```mermaid
flowchart TB
    build(["siann.Index(xb, metric, recall=?)"]) --> target{"recall<br/>target?"}
    target -- no --> exact["exact search"]
    target -- yes --> ivf["IVF: siann's k-means lists,<br/>nprobe calibrated to the target"]
    ivf --> cagra["graph: 64 links per vector (graph_degree=),<br/>search widths calibrated to the target"]
    cagra --> table["every path timed at 1 to 4,096 queries:<br/>a table of the fastest at each batch size"]
    table --> everywhere{"exact search the fastest<br/>at every size?"}
    everywhere -- yes --> exact
    everywhere -- no --> approx["the table routes each search"]
    exact --> ebatch{"GPU, and a batch<br/>above the metric's threshold?"}
    ebatch -- yes --> ge["GPU kernels<br/>L2, cosine, inner product: matrix multiply + two-stage top-k<br/>L1, L-infinity: tiled kernel + top-k"]
    ebatch -- no --> metric{"metric?"}
    metric -- "L2, cosine, inner product" --> cb["BLAS from Rust + Rust top-k"]
    metric -- "L1, L-infinity" --> cr["Rust blocked kernel"]
    approx --> paths["the table's path for the batch size:<br/>the graph or the IVF, on the CPU or the GPU,<br/>or exact search"]
```

### From a recall target to an index

`siann.Index(xb, metric, recall=0.95)` turns a recall target into an IVF, a graph and their settings, in about
10-20 seconds for a million vectors on an M3 Max:

1. **The lists:** about 4 sqrt(n) of them, from siann's k-means, stored as bytes where every coordinate is an
   integer from 0 to 255 (lossless), otherwise as float16 on the GPU (recall moves by at most 0.001) and float32
   on the CPU.
2. **Calibration:** a sample of 1,000 queries is searched exactly, then with the IVF at a doubling nprobe until
   it reaches the target recall@10, and a bisection finds the smallest nprobe that does. The sample is the
   index's own vectors unless representative queries are given (`calibration_queries=`). A neighbor counts as
   found when it is no farther than the true 10th, so that ties broken differently are not misses.
3. **The graph:** a CAGRA graph over the same vectors, its search widths on the CPU and the GPU calibrated to the
   target on the same sample.
4. **Routing:** a table of paths for batch sizes doubling from 1 to 4,096, by siann's defaults (no timing:
   the CPU for single queries and small batches, the GPU for large ones, the graph wherever there is one; the
   Rust crate's `routes::default_table`). With `tune=True`, or `index.tune()` on a built index, every path is
   timed at those sizes instead: exact search and each of the IVF's and the graph's searches, on each device,
   on distinct calibration queries, and a measured path replaces the default only where it is 10% faster. A
   search takes the entry of the largest size at or below its batch ([TUNING](TUNING.md)).
5. **IVF or exact:** tuned, where exact search is the fastest at every size, the index keeps exact search alone.

Exact search routes by a threshold: for each metric, the batch size from which the GPU is faster, siann's
default or measured by `index.tune()` ([TUNING](TUNING.md#exact-search-gpu-or-cpu)). Every choice can be overridden: `kind=`, `device=`, and for one
search `nprobe=`, `ef=` or `path=`.

The target holds on average for queries like the calibration sample: on new queries recall lands within a few
thousandths of it, either side ([TUNING](TUNING.md#calibration-meeting-the-recall-target-on-your-queries)).

### Threads

An index can be searched from several threads at once and changed while it is searched. Each search takes a
snapshot of the index; changes replace the arrays they change rather than writing into them, under a lock, so a
snapshot never mixes two states. Searches run in parallel, changes one at a time, and a search that began before
a change returns results from before it.

siann's threads are its own: its Rust engine runs on Rust's rayon pools, and the BLAS it calls is single-threaded
inside its wheels (a static OpenBLAS on Linux and Windows, Accelerate on macOS), so it links no OpenMP runtime. It can
therefore share a process with libraries that do, PyTorch and FAISS among them, which cannot share one with each
other on macOS: each loads its own OpenMP runtime, and the second aborts. (siann's PyTorch backend brings PyTorch's
runtime with PyTorch, used alone.)

### Memory

On Apple silicon the GPU's memory is the machine's, so a GPU search that outgrows it does not fail: the system
swaps or stalls. siann keeps each GPU call within a budget, 4 GB or a quarter of the GPU's recommended working
set, whichever is smaller:

- Large batches are searched in equal chunks, and every call is also sized to finish within about half a second
  (macOS ends GPU commands that run for seconds). Splitting never changes results.
- MLX's cache of freed buffers is capped at the budget, unless the program set a lower cap: enough to keep one
  call's buffers for the next, so that searches keep their speed, and no more, so that a build does not hold
  gigabytes of buffers it has finished with.
- An index whose GPU copy would take more than half the working set stays on the CPU; `index.plan` says so.
- Routing makes and times every path, each with its copy of the vectors on the GPU; once it has chosen, the copies
  of paths no batch size routes to are freed, and made again if a search asks for one (`device=` or `path=`).
  `index.plan` says which. A DBpedia graph index (990,000 vectors of 1,536 dimensions) then holds 2.95 GiB on
  the GPU instead of 14.4 (`benchmarks/build_memory.py`, `build_memory_dbpedia_graph.txt`).

On the CPU the vectors are held once. An index keeps the array it was given, not a copy, where it is a C-contiguous
float32 array, and siann's engine reads that array in place rather than copying it in; the array is made
read-only, because a change to it would change the index unseen. The IVF's lists are a second copy, reordered list
by list (bytes where the data allows), and the graph's search reads float16 copies of the rows from 256
dimensions. A file the Rust crate loads gives it its own copy.

### Saving and loading

`index.save(path)` writes one NumPy `.npz` file, read back with pickling disabled: the vectors, the IVF's
centroids and lists, the graph's links (an HNSW graph's upper layers too), the calibration sample, and a JSON
header with the settings, the routes and the plan. A loaded index is as it was saved, on any machine: the data's
decisions (the lists, nprobe, the graph, its widths and early-termination rules, the choice of method), so each path
returns the same neighbors anywhere, and the machine's (the routes, exact search's GPU threshold and the CPU's
choices: a split query's threads and pieces, the BLAS's batch size), which decide which path a search takes and how
fast it runs: for exact search, never what it finds; for approximate search, a GPU's path (its own graph search, its
float16 lists) can return other neighbors than the CPU's, at the same recall target (the float16 lists change the 10
nearest for 0-0.6% of queries and recall by at most 0.0004 at recall 0.95 on SIFT1M, GloVe-100, Music-100 and
DBpedia: `ivf_lists_float16.py`, `ivf_lists_float16_mac.txt`). Where there is a GPU or TPU, the
default routes use it. The plan names the machine they were measured on; where it is not this one, `index.tune()`
measures this one. The Rust crate reads the same file, and takes its routes, choices, rules and layers as saved.

### Changing an index

`index.add(x, ids=)` adds vectors and `index.remove(ids)` removes them; searches return each vector's id. Changes
are gathered rather than applied one by one:

```mermaid
flowchart LR
    add(["add(x)"]) --> asg["each vector's list found now<br/>(an IVF: its nearest centroid)"] --> buf["a buffer,<br/>searched exactly"]
    buf -- "10,000 vectors, or 1% of the index" --> merge["merge: the lists rebuilt,<br/>a graph extended,<br/>nprobe recalibrated"]
    rm(["remove(ids)"]) --> mask["a mask: searches<br/>drop those rows"]
    mask -- "512 rows" --> merge
    merge -- "largest list doubled against the mean,<br/>or the index doubled" --> recl["re-cluster: k-means again,<br/>a graph rebuilt,<br/>routes set again"]
```

- Added vectors join the lists of their nearest centroids, which keeps recall at the calibrated nprobe as a
  collection grows; nprobe is recalibrated at every merge so that the target keeps holding. Inserting without
  re-clustering costs speed through unbalanced lists, hence the re-clustering rule.
- Removed vectors are masked, and searches fetch more neighbors to make up for them, so results stay exact.
- **A graph is extended at a merge,** whoever built it: each added vector's candidates are found by searching the
  graph and among the other added vectors, its links chosen by detours as siann's build chooses them, and the
  graph vectors it links to take it into the reverse half of their lists, nearest first (a vector left with no
  link into it is linked back). A merge of 10,000 takes about 0.4 s on an M3 Max, against 2.4 s for a full build at
  300,000 vectors and 11-17 s at a million; a graph extended ten times needs the same search width as a rebuilt one
  at recall 0.95 (`benchmarks/graph_extend.py`, `graph_extend.txt`). After removals (rows compacted) or a
  re-clustering (the index doubled, or its lists grew lopsided) the graph is rebuilt, which also bounds how far
  merge after merge of extends drifts from a rebuilt graph.
- An index can start empty and grow by `add()`; the choice between an IVF and exact search is made at the first
  merge and again each time the index doubles. `index.calibrate(queries)` gives real queries later.

A graph over SIFT's first 200,000 vectors grown to 300,000 by ten merges of 10,000, against one built over all
300,000 at once; searched on the M3 Max's CPU, the narrowest width reaching recall@10 0.95 and 0.99 on 1,000 of
SIFT's queries, and queries per second at the 0.95 width on 2,000 others (`graph_extend.py`, `graph_extend.txt`;
cuVS's graph built on a T4 by `cuvs_export.py`):

| Graph at 300,000 | Built or grown in | Width for 0.95 / 0.99 | Queries per second at 0.95: single / batches of 100 |
| --- | --- | --- | --- |
| Rebuilt by siann | 2.43 s | 40 / 96 | 11,771 / 68,372 |
| siann's, extended 10 times | 0.37-0.42 s a merge | 40 / 112 | 13,126 / 114,010 |
| cuVS's, extended 10 times | 0.37-0.41 s a merge | 40 / 96 | 12,187 / 100,259 |

A merge's cost grows with the vectors added, not the graph's size. Every vector stays reachable in all three.

## Distances

- **L2** (Euclidean): the square root of the sum of squared differences; searches compare squared distances.
- **L1** (Manhattan): the sum of absolute differences, with no matrix-multiply form, which makes it the harder
  case and the one where siann gains most.
- **L-infinity** (Chebyshev): the largest absolute difference, through L1's kernels with a running maximum.
- **Inner product:** q·x, largest first; siann ranks by -q·x so that smaller is nearer, as for the distances.
- **Cosine:** vectors normalized to unit length rank by cosine as they rank by L2, so cosine search is L2 search on
  normalized vectors ([DATASETS](DATASETS.md)).

## The search methods

### Exact search

Exact search computes every query-to-vector distance and keeps each query's k smallest. **L2 as a matrix
multiply:** `|q - x|² = |q|² - 2 q·x + |x|²`, and `|q|²` does not change a query's ranking, so a tile of queries
Q against the vectors X needs `|x|² - 2 Q Xᵀ`: one matrix multiply, which GPUs and BLAS run near their peak,
plus the vectors' norms, computed once. Inner product is the same multiply without the norms. **L1 and
L-infinity** have no such form, so kernels laid out like a matrix multiply read each vector once for many
queries. **Top-k selection** over a million distances costs as much as the distances unless done carefully (see
the kernels).

### IVF: approximate search

An IVF (inverted file) index clusters the vectors and searches only the clusters nearest the query, trading a
little recall for a large cut in work.

**Building.** siann's k-means (10 iterations on a sample, on the GPU where there is one) finds the centroids, and
each vector goes to the list of its nearest centroid. Inner-product lists are assigned by L2: by inner product,
centroids pointing towards long vectors attract much of the data and the lists fall out of balance. Queries
always probe by the search metric.

**Searching.** A query's nprobe nearest centroids (the coarse step) give the lists to scan, and the k nearest
vectors in them are the answer; more lists, more recall and more cost (on SIFT1M, nprobe 16 finds 84% of the true
neighbors, 64 finds 97%). Three scans find the same neighbors in different orders of work:

```mermaid
flowchart TB
    qs(["queries"]) --> coarse["coarse step: each query's nprobe<br/>nearest centroids"]
    coarse --> mode{"scan"}
    mode -- "query-major" --> qm["each query walks its own lists"]
    mode -- "list-major, large batches" --> grp["group the queries by list"] --> lm["read each list once<br/>for all the queries that probe it"]
    mode -- "split, one query" --> sp["one query's lists in pieces<br/>over threads of its own"]
    qm --> merge["each query's best k"]
    lm --> merge
    sp --> merge
```

Query-major is cheap for one query but reads a popular list once per query in a batch; list-major reads each list
once for every query that probes it; a split query trades threads for latency. Which pays depends on the batch and
nprobe, so each index measures it. Ties are broken by id, so the three scans of the same lists return the same
neighbors. For a batch by L2, cosine or inner product, the coarse step can be one BLAS multiply of the queries by
the centroids, another route each index measures; BLAS rounds distances differently, so a near-tie can fall the
other way, as it can between float16 lists on the GPU and float32 ones on the CPU.

**List storage.** A scan of many lists is limited by memory traffic, so lists can be stored smaller, with distances
still computed in float32: float16 (half the bytes; exact on SIFT, recall within 0.001 elsewhere) or bytes, for
data whose coordinates are integers from 0 to 255 (lossless).

### Graph: approximate search

A graph index links each vector to some of its near neighbors and searches by walking the links, keeping the best
candidates found, so a query touches far fewer vectors than an IVF scans. siann's graphs are CAGRA graphs: one
level, 64 links per vector by default, as cuVS's (`graph_degree=`: 16, 32, 64 or 128, each vector's links pruned
from twice as many nearest). Against 32, 64 searched 1.1-1.3 times as fast on the CPU on SIFT1M, GloVe-100 and
NYTimes-256 (`graph_degree.py`) and on Apple's GPU 1.50-1.52 times on GloVe-100, level on SIFT1M (`metal_degree.py`),
and left the calibrated width room where 32 needed nearly the widest search siann tries (GloVe-100 479 against
1,023, NYTimes-256 524 against 1,024); it costs build time and memory, less than the doubled links suggest, because
calibration at the narrower width offsets part of the slower build: the whole build 1.47, 1.17 and 0.95 times as long
(SIFT1M, GloVe-100, NYTimes-256), peak memory 0-18% more, the saved index 11-49% larger (the links are a small part of
it where the vectors are large; `degree_cost.py`, three builds a side, `degree_cost_mac.txt`). On an NVIDIA T4, 64 links
on SIFT1M searched 1.12-1.15 times as fast as 32 in single queries and 1.09-1.10 in batches of 100, level in batches
of 1,000 and 0.96-0.97 times in batches of 4,000, at the same recall, and built in about twice the time (72-91 s
against 34-36 s; `nvidia_degree_rules.py`, two builds a side, `nvidia_release_t4.txt`). siann's GPU searches take each
degree, Metal expanding a node's links 32 at a time.
It also searches HNSW graphs FAISS built (below).

**Building.** siann's builder runs wherever siann does, on the CPU or a GPU, for every metric: each vector's nearest (twice the degree: 128 by default), found roughly by the
index's own IVF, then CAGRA's pruning in Rust, which keeps the links with the fewest detours (other links that
reach the same vector through a shorter path) and gives half of each list to reverse links, so that every vector
can be reached. Ranks decide, not distances, so one builder serves every metric. On an M3 Max it builds SIFT1M's
graph in 10.9 s and Music-100's and GloVe's in 16.3 and 16.8 s, most of it finding each vector's 64 nearest; on 4
Linux CPUs without a GPU SIFT1M's takes 49.9 s and searches as well (`benchmarks/graph_build.py`,
`graph_build_*.txt`). That first step can be rough: the 64 nearest found with 16 lists probed hold 64-83% of the
true ones (78% on SIFT1M), and the pruning makes up for it. SIFT1M's graph reaches recall 0.95 at width 40,
against 35.5 when 64 lists are probed (96% of the true ones), a graph 9% faster to search but twice as slow to
build, 21.2 s (`graph_build.py --dataset sift --builder siann --knn-nprobe 64`, `graph_build_sift_nprobe64.txt`).
On an NVIDIA GPU the step runs through the IVF's Triton scan: 212,700 vectors per second on a T4 against 20,556
by exact search on the same GPU, 0.9 s against 9.7 s for 200,000 vectors (`nvidia_all_t4_3.2.0.txt`).

Which scan finds the 64 nearest (on the CPU with or without BLAS, or on the GPU) is by default a rule: the GPU's on
NVIDIA, and on an Apple GPU from 768 dimensions, else the CPU's through BLAS for L2, cosine and inner product, the
CPU's own otherwise. The scan's distances grow with the dimension and its choice of the nearest does not, so the GPU
overtakes the CPU as vectors grow: on an M3 Max its scan ran at 0.36 of the CPU's through BLAS at 128 dimensions,
1.10 at 512 and 2.26 at 1,536 (200,000 clustered vectors), and built DBpedia's graph 3.3 times as fast. The cut at
768 is a coarse one above that crossover, for Macs whose GPU is smaller beside their CPU. With `tune=True` it
is timed when the graph is built, interleaved (several rounds, every scan in each, the order reversed every other
round; the default kept unless another is 10% faster).
They find nearly the same neighbors, not always the same (near-ties, and the GPU's float16 lists), and build what
is, in effect, the same graph: the CPU's scan and the GPU's left 0.08% of DBpedia's links different (its first
200,000) and 0.15% of GloVe-100's, the calibrated widths equal or one apart, and held-out recall at one width within
0.0001 (`knn_scan_graphs.py`, `knn_scan_graphs_mac.txt`). By the rule, or
with one scan named (`graph_knn_scan="cpu"`, `"cpu-blas"` or `"gpu"`), a build repeats exactly on the same machine;
timed, a rebuild can differ slightly when another scan wins, as on a busy machine. The plan and the saved index
record the scan used either way.

**Any metric.** By L1 on SIFT1M, at recall 0.95 the graph answers 242,482 queries per second on the CPU against
siann's IVF's 38,920, 6.2 times as fast. By L-infinity, SIFT's integer coordinates make distances tie massively and
neither reaches 0.95 in the widths tried; at matched recall (around 0.77) the graph is again about 6 times the IVF
(`graph_build.py --dataset sift --metric l1|linf --ivf`, `graph_build_sift_l1.txt`, `graph_build_sift_linf.txt`).

**Searching on the CPU.** A best-first search in Rust keeps the `ef` nearest found so far, starting from entry
vectors spread through the collection (the vector nearest the mean and others evenly through the rows), and
computes its neighbors' distances four rows at a time in vector instructions. Every query pays for the distances to
its entry vectors before its first step. By default there are about 256; calibration also tries about 16 and keeps
them where they reach the recall target with at least 10% fewer distances on the calibration sample, as on a graph
that is one connected mass, and the saved index keeps the choice (files from before it start from 256). A graph of
separate clusters keeps 256: from 16, most clusters would have no entry vector and their queries no way in (recall
0.28 against a target of 0.9 on 60 clusters at 32 links, where 256 reach 1.0; at 64 links the graph joins those
clusters, and 16 suffice). At recall 0.95, on a Mac (M3 Max, the two sets
of indexes timed alternately in one process), about 16 entry vectors search SIFT1M 1.07-1.08 times as fast as 256
(single queries and batches of 100 and 9,000), its first 100,000 vectors 1.08-1.13 times and 10,000 1.16-1.17
times, and Music-100 (inner product) 1.04-1.07 times; GloVe-100 keeps 256 (16 save too little), unchanged
(`graph_entries.py --ab`, `graph_entries_ab.json`).
`entries="cuvs"` starts every search, on the CPU and the GPU, from the nodes NVIDIA cuVS's CAGRA search starts from
instead, for comparisons with cuVS from the same starts: for a search w wide, node i of round32(w) + the degree (w
rounded up to a multiple of 32, as cuVS rounds its list) is xorshift64(i ^ 0x128394) mod n (cuVS's single-CTA
search with its default seeding, one node expanded per step, as read in cuVS 26.12), repeats left out, and the
nearest w begin the search; the GPU searches merge the starts past their width in as they merge an expansion's links.
Where it pays, the search also stops early, by one of two families of rules, named by the evidence they read, each
with published instances credited here in order of appearance.
**Distance-based termination** stops a search before it expands a candidate more than (1 + gamma) times as far as the
10th nearest found so far (the k-th where a search asks for more than 10). NGT's search (Iwasaki and Miyazaki, 2018)
stops by this condition, measured from the k-th nearest; GGNN's (Groh et al., 2019) by an added margin in place of
the factor, scaled by the nearest found, which loses where queries have duplicates among the data (the CAGRA study);
ParlayANN (2024) uses NGT's; Al-Jazzazi et al. (2025) named it Adaptive Beam Search, analyzed it, and drop the width,
tuning gamma for each k. siann keeps the width as a bound, a cap of 1.5 times the calibrated one, and stops on
whichever condition comes first: without a bound, a search whose candidates lie at nearly the same distance runs long.
It measures against the 10th so that one gamma, tuned at k = 10, serves every k: measured against the first, a search
for one neighbor would stop almost at once. A candidate found already beyond that bound is never queued for expansion
(it would stop the search when reached, and the bound only falls), as Al-Jazzazi et al. recommend: the queue stays
smaller and nothing else changes, which a test checks result for result. It needs distances: on the inner product,
whose scores are not distances, the search never stops on distance.
**Rank-based termination** stops a search after p expansions in a row without progress (its patience), an expansion
making progress where a node it reached entered the nearest found down to a rank (its depth, at least k). It needs
ranks only, so it applies to the inner product too. Proxima (Xu et al., 2023) stops once its k nearest have held for
several iterations; Patience in Proximity (Teofili and Lin, 2025) counts candidates visited and lets a share of the k
nearest change (at k = 10, any share above 90% means unchanged); KBest (Ma et al., 2025) stops after a patience of
insertions beyond a depth; Terminus (Lu, Cidon and Freedman, 2026) weighs each node by the rank it enters at,
exp(-(r/tau)^beta), and counts an expansion whose weights sum to at most epsilon as one without progress. By default
siann uses a step (weight 1 down to the depth, 0 beyond), with which the rule needs two settings, the depth and the
patience: in the CAGRA study the decaying weights did no better than the step, whose depth they in effect choose, so
they apply only where given (`stop={"patience": ..., "tau": ..., "beta": ..., "epsilon": ...}`). siann counts
expansions rather than candidates visited: at k = 10 one visit replaces at most one of the 10, and counted per
expansion the rule did as well or better on the CAGRA study's graphs, at one check per expansion. A deeper depth than
10 computed 11-18% fewer distances on GloVe-100 and NYTimes-256 there, and 0-4% fewer elsewhere.
With both, a search stops on whichever fires first. Calibration (`stop="auto"`) tunes distance-based termination
where there are distances, and rank-based termination only where the distance-based saves too little to be kept or
cannot apply (the rank-based never did better where the distance-based paid, and tuning it costs calibration time),
each alone on the calibration sample to the smallest setting that reaches the target, gamma by bisection, the
patience over expansions up to 4,096 at each depth of 10, 16, 32 and 64, shallowest first, each depth's bisection
within the patience the last needed (a deeper depth counts at least as much as progress, so it never needs a longer
one: the same settings for fewer searches), the depth of fewest distances kept (at the default out-degree of 64 it chose depth 10 itself on SIFT-1M, NYTimes-256
and Music-100 and matched depth 10's speed where it chose deeper, for a few seconds more calibration; on sparser graphs
a deeper depth computes fewer distances and runs faster, `rank_depth.py`, `rank_depth.json`) (together the two rules never saved
more than the distance-based alone, so "auto" does not try them together), then keeps the one that computes fewest
distances where it saves at least 10% of them, or 25% where the search reads bytes: the rules' bookkeeping costs about
the same per step whatever a distance costs, so cheap distances need the larger saving (13% fewer distances ran
1.00-1.02 times as fast on SIFT1M's bytes, 1.05-1.08 times on its float32 rows and 1.11-1.17 times on GIST-960's,
`stop_gain.py`, `stop_gain.json`); `stop="distance"`, `"rank"` or `"both"` (both together, the rank-based patience at
twice its own) keeps that rule wherever it reaches the target, `stop="none"` none, and `stop={"gamma": ...,
"patience": ..., "depth": ...}` (the distance-based key, the rank-based, or both; depth 10 if not given) keeps the
settings given, whatever recall they reach, the plan stating it. With `tune=True` or `index.tune()`, `"auto"` instead times each option that
reaches the target against the width alone on the calibration queries (interleaved, five rounds) and keeps a rule
only where it is measurably faster on this machine (the margin routing uses), since what the bookkeeping costs differs
by machine and dimension. A rule is tuned on the calibration sample, like the width, but a setting counts as reaching the
target only where the whole sample does and each half of it (alternate queries) reaches the target or, where the
width alone falls short of it on that half, the width alone's recall there, within one standard error of a half's
recall (sqrt(t (1 - t) / (n k)): about 0.003 for halves of 500 queries at k 10). The whole sample alone let a rule
spend the sample's luck: rank-based termination on Music-100 kept a patience that reached 0.95 there and 0.9434 on held-out
queries, against the width alone's 0.9504; with the halves, 0.9466, and distance-based termination within 0.001 of the
width alone on GloVe-100 and NYTimes-256 on the CPU and the GPU (`rules_calibration_check.py`,
`rules_calibration_check_mac.txt`). So on other queries a rule's recall varies about the width alone's, without a
margin (a test checks it within sampling error). The saved
index keeps the choice, the plan says what was tried and decided, and `index.stop` gives the kept rule's settings
(the Rust crate's `Index::graph_rules`). One search can apply another, `search(..., stop=...)` or
`graph_stats(..., stop=...)` ("none" or settings), passed with that call to the search rather than set on the
shared graph, so concurrent searches keep theirs: one graph studied under any rule without a rebuild. Such a search
runs at the index's width, on the CPU the rule's cap where a rule is kept, so `stop="none"` alone shows what the rule
changes at that width; `index.stop["ef_alone"]`, the width calibration found reaching the target without a rule,
passed as `ef=` beside it, gives the search as calibrated without one, the comparison at the same recall (the GPU's
rules are tuned at its own width, so there `stop="none"` alone is that comparison). The rules cost
bookkeeping beside each step, so smaller savings do not pay. At matched held-out recall on a Mac (M3 Max, seven
interleaved rounds, batches of 1,000, single queries within a few percent), distance-based termination as calibration
tunes it searches SIFT1M (L2) 1.01 times as fast for 14% fewer distances and GIST-960 1.19 times for 15%, but
GloVe-100 1.53 times for 36% and NYTimes-256 1.72 times for 47%; on HNSW graphs FAISS built, searched by siann,
SIFT1M 1.06 times and GloVe-100 1.58 times for 38% fewer, and the two rules together no more than distance-based termination alone (`graph_rules.py`, `graph_rules.json`). Rank-based termination, its depth tuned with its patience, gains less:
GloVe-100 1.19-1.23 times (depth 16), NYTimes-256 1.39-1.41 times (depth 64), FAISS's HNSW of GloVe-100 1.29-1.32
times (depth 32), GIST-960 1.03-1.09 times (depth 64), and on SIFT1M 0.83-0.93 times, where distance-based termination is
kept instead; at depth 10 it had gained 1.11 times on GloVe-100 and 1.21 on NYTimes-256
(`graph_rules.json`; the rank-based rule: `graph_rules.py --recalibrate`, `graph_rules_terminus.json`, the same seven
interleaved rounds). SIFT1M by L1 and
L-infinity save 11-14% of the distances and search 0.92-1.11 times as fast (`graph_stop.py`,
`graph_stop_sift_l1_linf.json`). Against FAISS on the CPU, one factor at a time (`faiss_factored.py`, `faiss_factored_*.json`;
SIFT1M, GloVe-100, NYTimes-256, recall 0.95 held out, single queries and batches of 1,000), FAISS's HNSW built with
M 16 and 32, efConstruction 40 and 200, float32 and compressed: siann's search of FAISS's own graph, both reading
float32 rows at FAISS's width (the same results up to ties and rounding), is 1.13 times FAISS's on SIFT1M,
1.34-1.50 times on GloVe-100 and 0.97-1.06 times on NYTimes-256, whose graph (M 32, 64 links a vector on its bottom
layer) leaves the least to gain; with distance-based termination, at matched recall, 1.18-2.30 times. With the engine,
storage and recall the same, the graph decides too: siann searches its own CAGRA graph (32 links a vector) 1.03-1.12
times as fast as FAISS's best-tuned HNSW graph on SIFT1M, but 0.77-0.82 times on GloVe-100 and 0.49-0.51 times on
NYTimes-256, where HNSW's denser graph (64 links on its bottom layer, efConstruction 200) does better; a weakly
built HNSW graph (efConstruction 40) reverses that on GloVe-100 and cannot reach recall 0.95 at all on
NYTimes-256. At matched degree (siann's builder set to 64 links, pruned from 128 nearest, as cuVS builds), CAGRA's
graph is 1.05-1.08 times HNSW's on SIFT1M and 0.97 times on GloVe-100, but 0.64-0.65 times on NYTimes-256; 64 links
search 1.1-1.3 times as fast as 32 at matched recall on all three (`graph_degree.py`, `graph_degree_*.json`).
HNSW's lead on NYTimes-256 is its bottom layer's construction, not its hierarchy: with the upper layers switched off,
the bottom layer entered from 16 or 256 spread entry vectors needs the same width and distances at the same recall
as with the descent (NYTimes-256: width 234-235 and about 8,000 distances against CAGRA's 416 and 11,893; GloVe-100
alike, the two graphs close), and searches as fast (`graph_entry.py`, `graph_entry_*.json`). Reading compressed rows, siann searches its CAGRA graph 1.80-1.88 times as fast as reading float32 on
SIFT1M (bytes) and 1.24-1.83 times on NYTimes-256 (float16). Served by siann as it runs by default (its storage, the rule its calibration keeps),
FAISS's own best-tuned graphs search 1.95-2.41 times as fast as FAISS's search of them on SIFT1M and GloVe-100 and
3.35-5.36 times on NYTimes-256 at matched recall (`faiss_hnsw_rules.py`, `faiss_hnsw_rules_best.json`). End to end,
siann as it runs by default is 1.12-1.70 times FAISS's fastest configuration, M 32 and efConstruction 200 on all three (compressed on SIFT1M and NYTimes-256),
over three FAISS builds. From 256 dimensions it reads float16 copies of the rows, converted by the processor's own
instruction inside the distance loop (`fcvtl` on ARM, F16C on x86-64) with the arithmetic in the same order, so
the distances equal those of the rows widened; the finish scores results from the float32 vectors. On DBpedia
(1,536 dimensions) that is 1.16 times faster for single queries and 1.55 times in batches of 100.
`index.graph_stats(xq, k, ef=)` runs the same search with its work counted, for studying how hard a graph is to
search: for each query the vectors it expanded (hops) and the distances it computed, and for each neighbor the hop
at which the search first reached it, with the width it ran at. The search stops only once every vector among its
best (as many as its width) has been expanded, so its hops are at least its width; the hops beyond it, vectors
expanded and then dropped for nearer ones, the distances and the hops at which neighbors are reached are what
tell graphs apart. With `expanded=True` it also records the vectors each query expanded, in order: with the links,
the vectors whose distances it computed, and so how near it came to a neighbor it missed (one it saw is kept,
with exact distances and a width of at least k, since fewer than k vectors are nearer). With `trace=True` it
records every vector each query computed the distance of, in order, with its distance (the search's own score),
the hop during which it was seen, the vector whose expansion reached it, and whether it entered the search's best
when seen (`GraphStats.trace`, a `GraphTrace`). After hop t the search's best are the nearest of the vectors seen by
then (one it turned away was worse than its worst, which only falls), so the trace holds the search's whole state at
every step: the distances so far, the k nearest, whether a hop changed them, the vectors waiting in its queue and the
candidate that ended the search (`GraphTrace`'s methods). A stopping rule that would have stopped the search
sooner can be replayed from one trace of it without a rule, at any setting, at the engine's speed: the tests replay
Distance-based termination and rank-based termination that way and find exactly the distances siann's search with the rule computes. The
trace is the CPU's (the GPU searches are not traced) and is checked step for step against `siann._reference`. Its
neighbors are the search's; the counting is compiled out of ordinary searches.

**Searching on the GPU** is siann's own beam search: on Apple's GPUs in Metal; on NVIDIA's in Triton, or in CUDA (the
Metal design, `siann.cuda_graph`, compiled at run time through CuPy's NVRTC) where `index.tune()` found it faster. Each
query keeps its best candidates, expands the nearest not yet expanded, and merges in the distances of its links.
In Metal a query is one group of 32 threads, which take an expanded node's links 32 at a time (two rounds at 64
links, four at 128, all merged before the next step), its candidates in threadgroup memory with a table of vectors
already computed; that memory is 32 KB, which holds a search 1,024 wide up to 1,472 dimensions and 512 up to 4,800.
A wider search, at any dimension, runs the same kernel with its candidates, table and query in device memory
instead (the same neighbors, a test checks, at slower access), so the GPU searches as wide as calibration tries
(1,024); a GPU search that cannot reach the target even then is left out while the CPU's keeps the graph. On
both GPUs the search also applies the early-termination rules, checked before each expansion as the CPU's search
checks them: from the same starts and at the same width, the Metal and Triton searches and the CPU's find the same
neighbors in the same number of expansions, query for query, under distance-based termination and rank-based termination (a step at any
depth, or decaying weights; `test_metal_rules.py`, and `test_torch_nvidia.py` through Triton's interpreter). Calibration tunes the GPU's own settings, as it tunes the CPU's: the
GPU's search starts from as many vectors as its width, so the settings that pay can differ from the CPU's. Its work
is counted as its starting vectors plus its expansions times the degree, which the Metal and the Triton search share
exactly (not the distances each kernel computes: Metal's table of computed vectors saves some recomputing, Triton has
none), so every GPU keeps the same rules for the same data. They are tuned at the GPU's own width, not with the
CPU's cap of 1.5 times it: a GPU kernel's cost per expansion grows with the width (Metal merges into a sorted list,
Triton scans it), so a wider cap can cost more than the rule saves, where on the CPU it costs a heap operation. On
GloVe-100 at 64 links, a cap of 1.5 ran at 0.70-0.82 of the width alone's speed on an NVIDIA T4 (`nvidia_degree_rules.py
--rows rules`, `nvidia_release_t4_2.txt`) and at 0.70-1.49 on Apple's M3 Max by batch size; at the GPU's own width
Distance-based termination ran 1.00-1.17 times as fast as the width alone on the M3 Max, at the same recall
(`metal_rules_timing.py`, `metal_rules_timing_mac.txt`); on NYTimes-256 1.00-1.38 times, at recall 0.9436 against
0.9441; and rank-based termination, on Music-100 by inner product, 1.02-1.14 times, at held-out recall 0.9466 against the width
alone's 0.9504 (`metal_rules_timing_nytimes_mac.txt`,
`metal_rules_timing_music100_mac.txt`; at batches of 100 every rule ran level with the width alone). On GloVe-100's first 200,000 vectors the GPU keeps gamma
0.079, saving 28% of its work, against the CPU's 0.065 saving 23% of its distances; rank-based termination at depth 64, patience 42
against the CPU's 23, 19% against 14% (`metal_rules.py`, `metal_rules_mac.txt`). `index.stop["gpu"]` gives them.
Triton's search is slow at wide beams (about 140 queries per second at width 329 on the T4): it compares each new
link with every kept candidate and inserts candidates one at a time, where Metal's checks a table of computed vectors
and merges. The CUDA kernel is Metal's design (one warp of 32 threads per query, its candidates and table in shared
memory, the same merge and the same rules). It is not faster everywhere: on a T4 it ran 1.5-2.1 times the Triton
search's speed on GloVe-100 and 0.3-0.5 times on DBpedia's 1,536 dimensions (`gpu_timing.py`,
`results/gpu_timing_t4/`), so the Triton search is the default and `index.tune()` keeps the CUDA search only where it
times faster on the machine. Both find the CPU's neighbors in the
CPU's number of expansions from the same starts (`test_torch_nvidia.py` runs each test through both kernels, and the
NVIDIA coverage holds the CUDA kernel to `siann._reference` query for query). Two choices make it fast, measured on SIFT1M on an M3 Max (`metal_graph.py --dataset sift --spread`, `--slots 2`,
`--slots 16`; `metal_graph_sift_*.txt`):

- **Each lane computes its own candidate's whole distance,** rather than the 32 lanes sharing each candidate's
  coordinates and summing across them: 1.7-3.4 times faster.
- **The table of computed vectors keeps 4 slots per kept candidate:** 1.05-1.33 times faster than 2 slots, and
  1.2-1.7 times faster than 16 at widths 64 and 128 in batches of 10,000 (0.92 times at width 32). Threadgroup
  memory per query sets how many queries share a GPU core.

**Where a graph fails.** Data made of tight clusters far apart leaves each cluster linked only to itself, and a
search reaches only the clusters it starts in. At 32 links GloVe is hard for siann's graph (it does not reach
0.95 by width 256). The build measures this, and an index whose graph cannot reach the target
declines it and uses its IVF; `kind="graph"` (and an imported graph) raises instead, or with `require_recall=False` keeps the graph at its
widest search and records the recall it reached (`index.graph_recall`, on the CPU and on the GPU: the GPU's
search starts from as many vectors as its width, the CPU's from 16 or 256, so on such data the GPU's can reach more,
though below the target it is not used). The graph and the IVF find different
neighbors, each calibrated to the target on its own, so results can depend on the batch size's route; the plan says
so.

**HNSW graphs FAISS built** (`Index.from_hnsw`, a `faiss.IndexHNSWFlat` or its file) are searched as HNSW searches
them: each query descends the upper layers greedily from HNSW's entry point (on each layer, moving to the nearest
neighbor while one is nearer, as FAISS's `greedy_update_nearest`), and siann's best-first search runs on layer 0
from where the descent ends, over layer 0's links as FAISS built them (2M per vector, -1 in empty slots, nothing
pruned), its width calibrated and the early-termination rules tried as for a CAGRA graph. On the same graph at the
same width it returns exactly what FAISS's own search returns, computing one distance more per query (the entry
point's, which FAISS's statistics leave out; a test checks both, by L2, inner product, L1 and L-infinity). The upper layers are
saved beside layer 0 and loaded by the Rust crate. The descent runs on the CPU; siann's GPU search takes layer 0
alone, from spread starting nodes, as it takes a CAGRA graph (from spread entries the bottom layer needs the same
width and distances as with the descent, `graph_entry.py`), its links padded with empty slots to one of the GPU's
degrees (24 at M 12 become 32); added vectors join layer 0 by siann's extend, and a rebuild (after removals, or a re-clustering) replaces the
graph by a CAGRA graph siann builds. siann reads FAISS's file format itself (`_faiss.py`, from FAISS's
`index_write.cpp`: a file needs no FAISS installed; tested on files FAISS 1.7.4, 1.10.0 and 1.16.0 wrote, and
against FAISS's own reading of them), and an index passed in memory through FAISS's `serialize_index`, read the same
way. It reads `IndexHNSWFlat`, `IndexHNSWCagra` at float32 (its upper layers left aside where its `base_level_only`
says FAISS searches layer 0 alone from random entries; siann starts from its spread nodes instead) and either inside an
`IndexIDMap` (whose ids the index keeps); an index FAISS stores compressed (`IndexHNSWSQ`, `IndexHNSWPQ`,
`IndexHNSWCagra` at float16) is refused. `index.to_hnsw` writes the other way, any graph index's graph in FAISS's
format (`_faiss.hnsw_bytes`): a CAGRA graph as an `IndexHNSWCagra` (layer 0 alone, M half the degree, FAISS's level
probabilities as FAISS computes them), an imported HNSW graph as an `IndexHNSWFlat` with its layers, which FAISS reads
back byte for byte as it wrote it but for efConstruction and efSearch. `index.to_cagra` writes cuVS's CAGRA format
(`_cuvs.cagra_bytes`, formats 4 to 6 from cuVS's serializer; format 5 byte for byte as cuVS 26.06 writes it, format 6 as cuVS 26.12 does, which reads siann's files with every link), the
graph as it is, empty slots as the all-ones id cuVS's search skips.

## The kernels

### On GPUs and TPUs

siann's Apple GPU kernels are Metal source, written once and compiled by either backend, MLX or PyTorch's MPS
backend. On an NVIDIA GPU, siann's kernels are Triton, through PyTorch. On a TPU, its one kernel is written in Pallas,
JAX's kernel language, and called from PyTorch through TorchTPU.

**The two-stage top-k, the largest single gain.** The frameworks' own selection takes eight times as long as the
distances it selects from. siann selects in two stages: 512 threads per query each scan a strided share of the
row, keeping their best k in registers, then a small selection over the 512 × k survivors gives the final k, 35
times faster:

```mermaid
flowchart LR
    row["one query's row:<br/>1,000,000 distances"]
    row --> t0["thread 0 reads distances<br/>0, 512, 1,024, …<br/>and keeps its best k<br/>in registers"]
    row --> t1["thread 1 reads<br/>1, 513, 1,025, …"]
    row --> tm["…"]
    row --> t511["thread 511 reads<br/>511, 1,023, 1,535, …"]
    t0 --> s2["stage 2: the best k<br/>among 512 × k survivors"]
    t1 --> s2
    tm --> s2
    t511 --> s2
    s2 --> out["the query's<br/>k nearest"]
```

- **L1 and L-infinity as a tiled kernel:** each group of 16 × 16 threads computes a 64 × 64 block of distances
  from 16 dimensions at a time staged in threadgroup memory, so each vector is read from main memory once per 64
  queries. L-infinity costs the same as L1, where FAISS's takes three times its L1 time.
- **L2 as one fused multiply** (`addmm`), the distances of one tile of 256 queries held at a time.
- **The IVF's scans:** query-major with 128 threads per query, their best k merged in threadgroup memory;
  list-major with one group per list serving 16 queries at a time. Both read float16 and byte lists directly.
- **On NVIDIA:** L2, cosine and inner product as cuBLAS's multiply followed by a Triton selection kernel that keeps
  each query's best k in registers; L1 and L-infinity as one Triton kernel that computes and selects in a pass; the
  IVF as one Triton scan; the graph as a Triton beam search, its candidates in registers, or a CUDA beam search (the
  Metal design) where `index.tune()` found it faster. The Triton IVF scan
  is 33-70 times faster in batches than PyTorch's built-in operations on the same lists, which gather each
  query's probed lists, padded to the longest, into one tensor before computing a distance (`nvidia_all_t4_3.2.0.txt`).
  Where L2's time goes, and why the selection is siann's rather than `torch.topk`, is in
  [BACKENDS](BACKENDS.md#pytorch-cuda).
- **On a TPU:** exact search by L2, cosine and inner product as one Pallas kernel, for k up to 128. It computes each
  tile of scores on the TPU's matrix unit at full float32 precision and keeps each query's best k as it goes, so no
  distance matrix reaches memory; batches are padded to 128, 1,024 or 4,096 queries, so that a new batch size does
  not compile the kernel again. L1, L-infinity, larger k, the IVF and graphs stay on the CPU: a TPU is built for
  dense matrix products, not the scattered reads of an IVF scan or a graph search
  ([BACKENDS](BACKENDS.md#pytorch-tpu)).

### On the CPU

On the CPU everything runs in siann's Rust engine, the crate a Rust service serves with: every search, from
choosing the path to the final ranking, and every build step (k-means, the lists, the graph's optimization) is one
call through the bindings, which pass the arrays in and the results out. A Python program and a Rust service run
the same code, so they find the same neighbors at the same speed. Exact L2 and inner product, and the IVF's batched coarse step, go through a BLAS the
Rust code calls itself: Apple's Accelerate on macOS, and on Linux and Windows a single-threaded OpenBLAS built into
the wheels (a build from source links none there and runs siann's own kernels; on Windows OpenBLAS's AVX2 kernels on
every CPU, its AVX-512 ones left out because they crashed exact search in that build), each called from siann's own threads so that no second thread pool competes with them (each thread
multiplies its own share: exact search a share of the base vectors, multiplying and ranking each in turn; the IVF's
coarse step a share of the queries, or of the centroids where each thread would get only a few queries), so that
multiplying and ranking overlap rather than take turns. NumPy's BLAS plays no part, so no thread setting such as
`OMP_NUM_THREADS` or `OPENBLAS_NUM_THREADS` is needed. BLAS multiplies
2.5-3.2 times faster than siann's own kernel from 100 queries, which is why the crate links one rather than
leaving the multiply to NumPy (exact L2 on SIFT1M, on an M3 Max and on 4 Linux CPUs: `benchmarks/cpu_blas.py`, `cpu_blas_*.txt`).
Called from Rust, Accelerate runs as fast as through NumPy; on Linux OpenBLAS from Rust is 1.1-1.4 times NumPy's
path up to 100 queries and level at 1,000, and is not slowed when NumPy is imported first, whose OpenBLAS threads
then spin after each call and cost NumPy's path 8-22% (`cpu_blas_linux*.txt`). A matrix multiply in safe Rust was
measured as well: faer, on every core, on the same shapes. BLAS is faster at every shape, 1.2-5.0 times on the
Mac, whose Accelerate uses the chip's matrix units, and 1.1-10.4 times with OpenBLAS on Linux, most for single
queries and small batches (`numpy_gemm.py`, `faer_gemm/`, `gemm_*.txt`).

siann's threads are rayon's: one per core, and on a Mac with performance and efficiency cores one per performance
core (the Python package sets this; `RAYON_NUM_THREADS` overrides it). Accelerate multiplies on each core
cluster's own matrix unit, and threads that run on the efficiency cores are slower: on an M3 Max with one thread
per core, exact search through Accelerate ran about 30% slower at 8 queries once threads had moved there, and
siann's kernel at times 20% slower; with one per performance core neither slows
(`benchmarks/threads_efficiency_cores.py`, `threads_efficiency_cores.txt`). A Rust service sizes its own threads
(rayon's global pool): on such a Mac, one per performance core. Exact search's products go to a buffer each
thread keeps across calls, of up to 1 MB, rather than one allocated for every block.

- **L2 through BLAS, in cache-sized tiles:** the products of a tile of queries with a block of the base, ranked
  by a Rust top-k that keeps each query's best k across blocks. The tile size decides the speed: products of 4-8
  million values (16-32 MB) are fast, smaller ones pay each call's overhead and larger ones fall out of cache, so a
  tile keeps its product near 2^22 values, with up to 512 queries. On SIFT and GloVe this runs 1.7-1.9 times
  FAISS's flat index for 1,000 queries and 3.0-3.6 times for 100, where a tile of 128 x 8,192 runs 0.60 times;
  the multiply is most of the time (`blas_l2.py`, `blas_l2_*.txt`).
- **L1 and L-infinity, a blocked layout:** the vectors are stored in blocks of 8, dimension by dimension, and the
  inner loop compares 4 queries with one block, keeping 32 independent running sums that the compiler turns into
  vector instructions without reordering any additions: about 270 billion absolute differences per second,
  against FAISS's 70. Building the layout takes 0.10-0.13 s for a million vectors of 128 dimensions.
- **Threads:** each thread scans the base in cache-sized tiles for 32 queries; a batch below 512 queries also
  divides the base among threads and merges the results in the order one thread keeps, so the neighbors are the
  same. On SIFT1M by L1 and L-infinity that is 1.6-10.5 times faster below 512 queries (single L1 queries: 212 per
  second against 36) and level from 512 (`cpu_small_batch_ab.txt`, from siann 2.0.0's `cpu_small_batch.py --ab`).
- **The IVF:** query-major, one thread per query; list-major, each list with the exact kernel; a split single
  query on a thread pool of its own.
- **Byte lists:** an integer query is compared in exact integer arithmetic over a row-major copy of the lists.
- **float16:** Rust has no stable float16 type, so float16 values are stored as their 16-bit patterns and widened
  exactly; `crates/siann/src/half.rs` uses the processor's conversion instruction, and with the BLAS calls
  (`blas.rs`) it holds the crate's only `unsafe` code.

## Where FAISS is faster, and why

[BENCHMARKS](BENCHMARKS.md) has how much each side leads; the reasons where FAISS does:

- **Its GPU flat index for single L2 and cosine queries on a Mac** (siann's GPU 0.66 and 0.74 times): a single
  exact query is a matrix-vector product over every row, bound by memory, and FAISS's Metal path reads it faster
  than siann's GPU, which is slower there than siann's own CPU (which leads FAISS's CPU 1.66-1.77 times); from 100
  queries siann's GPU leads 2.3 times ([Exact search on a Mac](BENCHMARKS.md#exact-search-on-a-mac)).
- **Its CPU flat index for inner product in batches of 10,000 on a Mac** (0.79 times) ([Exact search on a
  Mac](BENCHMARKS.md#exact-search-on-a-mac)).
- **Its best-tuned HNSW graph on GloVe-100 and NYTimes-256** (M 32, efConstruction 200), as a graph: searched by
  siann's own engine, it needs less work than siann's CAGRA graph (siann's CAGRA graph 0.77-0.82 and 0.49-0.51
  times as fast, 0.97 and 0.64-0.65 times at a matched 64 links). On such data, FAISS's graph served by siann
  (`Index.from_hnsw`) is the faster choice ([Graph search on a Mac's
  CPU](BENCHMARKS.md#graph-search-on-a-macs-cpu-one-factor-at-a-time)).
- **Its HNSW on a Mac's CPU for GloVe's batches at recall 0.99,** where siann's IVF reaches recall 0.989 and FAISS's
  HNSW at most 0.959 (0.57-0.62 times) ([Approximate search on a Mac](BENCHMARKS.md#approximate-search-on-a-mac-each-librarys-fastest-path)).
- **Its GPU IVF for single queries on a Mac** (siann's GPU 0.30-0.76 times): a GPU call's fixed cost falls on one
  query; siann routes single queries to its CPU, and from 100 queries siann's GPU leads 2.4-36 times ([Approximate
  search on a Mac](BENCHMARKS.md#approximate-search-on-a-mac-each-librarys-fastest-path)).
- **On 4-CPU Linux machines,** on synthetic data: its HNSW leads siann's IVF at every batch size measured,
  and its IVF leads siann's in batches of 10 and 100 on ARM ([On Linux](BENCHMARKS.md#on-linux)); siann's graph there is in [The graph on
  Linux CPUs](BENCHMARKS.md#the-graph-on-linux-cpus).
- **Its GPU brute force on NVIDIA, for L2, inner product and cosine** (0.70-0.89 times up to batches of 100,
  0.91-0.98 at 1,000): both use cuBLAS's multiply, and FAISS's selection is the faster ([Exact search on NVIDIA GPUs](BENCHMARKS.md#exact-search-on-nvidia-gpus)).
- **Its GPU IVF for single queries on NVIDIA** (siann's GPU 0.22-0.28 times): FAISS answers 6,200-7,700 single
  queries per second on a T4, siann's GPU IVF and graph 1,380-2,160, their fixed cost per call spread over one
  query; siann routes single queries to its CPU, where FAISS's was not measured. From 100 queries siann's GPU
  leads ([The IVF on NVIDIA GPUs](BENCHMARKS.md#the-ivf-on-nvidia-gpus)).
