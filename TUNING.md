# Tuning

*Part of the [siann documentation](README.md#documentation).*

siann makes its choices from measurements, some taken on your data when an index is built and some on one
machine and a few datasets. This page covers what each choice depends on, what it is measured on by
default, and what to do when the defaults do not fit your data or your machine.

Two words name the two kinds of measurement. **Calibration** makes an approximate index meet its recall
target: it finds the fewest lists a query must scan (nprobe), and how wide a graph search must run, on a
sample of queries. **Tuning** measures where searches run fastest: exact search, the IVF or the graph, on the
CPU or the GPU, and with which scan. Every scan of the IVF returns the same neighbors, checked against exact
search; the graph finds neighbors of its own, calibrated to the same target. The two meet in approximate
search, where the same sample of queries calibrates the index and times its routes.

## What siann decides, and what you can do

| Decision | Measured on, by default | To improve it |
| --- | --- | --- |
| nprobe and the graph's search widths, for a recall target | 1,000 of the index's own vectors, when it is built | pass `calibration_queries=`, a sample of your queries, or later `index.calibrate(queries)` |
| Exact search, the IVF or the graph, CPU or GPU, which scan, by batch size | the same sample, every path timed at 1 to 4,096 queries per batch | pass `calibration_queries=`; `kind="exact"`, `"ivf"` or `"graph"` to choose the method; a profile's `ivf` thresholds to fix the routes |
| Exact search: CPU or GPU | siann's default profile, from an Apple M3 Max and about a million vectors | `siann.tune(xb)` on your data and machine |
| When an index that changes re-clusters | its lists' balance and size at each merge of added vectors | `index.recluster()`, when you choose |
| Whether an index that changes keeps a graph | kept, extended at each merge (10,000 added vectors or 1% of the index: about 0.4 s on an M3 Max), rebuilt at a re-clustering or after removals (11-17 s per million vectors) | `index.recluster()` to rebuild it when you choose; `kind="ivf"` to keep no graph |

Everything here is optional: `siann.Index(xb, metric)` and `siann.Index(xb, metric, recall=0.95)` need
nothing more. `index.plan` reports each choice, and what it was measured on.

## Calibration: meeting the recall target on your queries

`siann.Index(xb, metric, recall=0.95)` finds the nprobe that reaches the target on a sample of 1,000
queries. Without `calibration_queries=`, the sample is the index's own vectors (each one's own match left
out), and the target holds for queries like them. Real queries often differ, in either direction, and then
calibrating on them pays (a million vectors, target 0.95, recall measured on 9,000 other queries;
`benchmarks/index_recall.py`):

| Dataset | Calibrated on its own vectors | Calibrated on 1,000 queries |
| --- | --- | --- |
| SIFT1M, L2 | nprobe 38, recall 0.940: below the target | nprobe 46, recall 0.955 |
| Music-100, inner product | nprobe 129, recall 0.986: five times the lists needed | nprobe 25, recall 0.946, 2.0-2.8 times faster |

Calibrated on 1,000 queries, the target holds on average: recall on new queries lands within a few
thousandths of it, on either side, for the IVF and the graph alike. Music-100, target 0.95, each recall with its
standard error over the queries (`benchmarks/graph_calibration.py`, `graph_calibration_music100.txt`):

| Search | Width calibrated | On the 1,000 calibration queries | On 9,000 others |
| --- | ---: | --- | --- |
| IVF | nprobe 25 | 0.950 ± 0.004 | 0.947 ± 0.001 |
| Graph on the CPU | ef 57 | 0.950 ± 0.006 | 0.957 ± 0.002 |
| Graph on the GPU | itopk 63 | 0.951 ± 0.006 | 0.951 ± 0.002 |

The sample itself estimates recall to about ±0.004 for the IVF and ±0.006 for the graph, and siann takes the
smallest width at which it reaches the target. For a floor rather than an average, ask for a little more: for the
graph on the CPU, `recall=0.955` calibrates to ef 62 (0.960 on the other queries) and `recall=0.96` to ef 70
(0.964).

How wide a search the target needs depends mostly on the data: on GloVe-100 siann's graph needed a search 15
times as wide as on SIFT1M for the same recall ([What makes data hard to
search](DATASETS.md#what-makes-data-hard-to-search)).

Pass queries when you have them, drawn like the ones the index will serve; 1,000 are used. An index built
before you had them, or grown from empty, takes them later: `index.calibrate(queries)` recalibrates nprobe
on them at once and keeps them for every later recalibration. To trade recall
for speed by hand, `search(..., nprobe=)` overrides the calibrated value for one search, and `kind=` picks
exact search or the IVF regardless of which was faster.

## Approximate search: where each batch runs

Where an IVF search runs fastest depends on how many lists its queries scan, so no fixed threshold fits.
On SIFT1M at nprobe 46 the CPU is faster up to 16 queries per batch and the GPU's query-major scan up to
1,024; on GloVe-100 at nprobe 370 the GPU wins from 8 queries and its list-major scan at every size; on
Music-100 at nprobe 25 the CPU wins up to 64 and the GPU's query-major scan at every size measured, up to
4,096 (`benchmarks/ivf_routing.py`).

A graph adds paths of its own, and a band of batch sizes where it wins: on SIFT1M at recall 0.95 the plan
reads "queries per search 1-127: the CPU, through the graph; 128 and up: the GPU, through the graph", and on
Music-100 "1: the CPU, split over threads; 2-3: the CPU, query-major; 4-127: the CPU, through the graph;
128 and up: the GPU, through the graph" (`graph_index_*.txt`). Exact search is a route too, taken at the batch
sizes where it is fastest.

So an index routes each batch size by siann's defaults, which time nothing: single queries and small batches
go to the CPU and large batches to the GPU (from 256 queries on an Apple GPU, 64 for vectors of 1,024
dimensions and more, 16 on NVIDIA), through the graph wherever there is one, the IVF otherwise (a single query
split over threads; the GPU's list-major scan from 1,000 queries); a graph calibrated wider than 512 is searched
as if absent, the IVF being faster there (GloVe-100 at recall 0.95). The plan says so: "routing: siann's
defaults, not measured". The rules are the Rust crate's `routes::default_table`. Scored against the fastest path
measured at each batch size (`benchmarks/route_defaults.py`, `route_defaults.txt`: SIFT1M, Music-100, GloVe-100
and DBpedia on an M3 Max, SIFT1M and Music-100 on 4 Linux CPUs, SIFT on a T4), they are within 1% of it in most
cases, and fall short near the boundaries and where a machine favors another path: Music-100's batches on 4 Linux
CPUs run through the graph at 0.65-0.95 of the IVF's scan through BLAS (`routing_2.5.0_linux_defaults.txt`),
GloVe-100's IVF at 100 queries at 0.58-0.86 of its list-major scan, the T4's at 100 queries at 0.84. The
defaults are the same on every build and cost no time; from 2.5.0 they replace the routes measured at every build
before, which were faster in such cases.

To measure them, build with `tune=True`, or call `index.tune()` on a built index, at any time (after added
vectors too): every path is timed at 1 to 4,096 queries per batch, on the calibration queries (or those passed to
`tune`), and a measured path replaces the defaults' only where it was at least 10% faster, so that timing noise
cannot move a route that was right. Tuned, the route came within 1% of the fastest path at every batch size
measured, on an M3 Max (Music-100, 64 to 2,048 queries) and on 4 Linux CPUs (Music-100, 1 to 4,096), in each of
two builds (`routing_2.5.0_mac_tuned.txt`, `routing_2.5.0_linux_tuned.txt`). Like calibration, the timing is
only as representative as the queries: give `calibration_queries=` (or queries to `tune`) drawn like the ones
the index will serve. Calibration itself, the search widths that meet the recall target, is always done at
construction: it counts results rather than timing them. A saved index loads as it was saved, on any machine: its
routes, measured or siann's defaults, as they were; the plan names the machine they were measured on, and where
that is not this one, `index.tune()` measures this one ([IMPLEMENTATION](IMPLEMENTATION.md#saving-and-loading)).

Before routing, `tune` also measures two choices of how the CPU searches, whose best values depend on the machine:
the threads and pieces a single query split over threads takes (4 threads in 16 pieces by default), and the batch
size from which exact search goes through the BLAS rather than siann's own kernel (16 queries on macOS, 24 on
x86-64, 1 on other processors). The split's default was chosen across an M3 Max and 4 Linux ARM CPUs, whose own
best values differ (8 threads on the Linux CPUs, 4 on the M3 Max); the BLAS's from where it overtook the kernel
on an M3 Max (16-24 queries) and on GitHub's x86-64 and ARM runners (about 24, and from one query)
(`benchmarks/cpu_constants.py`, `cpu_constants_*.txt`). On another machine, `tune` measures them there; as for the
routes, a default is kept unless another value is at least 10% faster, the plan says what was measured ("the CPU
measured in 1.7 s: a single query split over 4 threads in 16 pieces; exact search through the BLAS from 16
queries"), and a saved index keeps them, as it keeps its routes. An exact index has no routes to
measure: its `tune()` measures the BLAS's batch size alone (`siann.tune` measures where its searches run, on the
CPU or the GPU).

To choose the path of one search yourself, pass `path=`: `index.search(xq, 10, path="cpu-graph")` searches
the graph on the CPU whatever the batch size, at its calibrated width. `index.paths` lists the paths an index
has: exact search ("cpu-exact", "gpu-exact"), the IVF's scans ("cpu-split", "cpu-query", "cpu-query-blas",
"cpu-list", "gpu-query", "gpu-list") and the graph's ("cpu-graph", "gpu-graph", and "gpu-plugin-graph" where a
plug-in also searches it). The IVF's scans find the same neighbors (the GPU's float16 lists aside), so the
choice among them changes only the speed; the graph and the IVF are each calibrated to the target on their own
and find different ones. `nprobe=` and `ef=` override the calibrated widths, the IVF's and the graph's, and keep
the search on that method. The Rust crate takes the same CPU paths and widths (`siann::Method::Path`,
`Index::paths`).

To fix the routes instead (the IVF's alone: a profile's thresholds take no graph or exact routes), give a
profile thresholds of its own: `siann.tune(xb, xq, recall=0.95)`
measures them on your data, or set them by hand:

```python
p = siann.Profile(siann.DEFAULT_PROFILE.cpu_below, "my thresholds",
                  ivf={"cpu_below": 32, "gpu_list_from": 2000, "cpu_list_from": 10 ** 9})
index = siann.Index(xb, "l2", recall=0.95, profile=p)
```

`cpu_below` is the batch size from which searches go to the GPU (a single query on the CPU is split over
threads), and `gpu_list_from` and `cpu_list_from` the sizes from which each device reads each list once
for all the queries that probe it. `cpu_blas_from` (L2, cosine and inner product) is the size from which the
CPU's other scan finds each query's lists with one BLAS matrix multiply for the batch; it pays on machines
with few cores, so a profile tuned on one machine may not suit another.

## Exact search: GPU or CPU

Where a GPU is available, `siann.Index` sends each exact search to the GPU or the CPU by its batch size: the
CPU below the profile's threshold for the metric, the GPU from it. A GPU call has a fixed cost that a large
batch spreads thin; the CPU's cost grows with the number of vectors searched. So where the two cross
depends on the metric, the hardware and the size of the collection.

**The default** comes from `siann.tune` on an Apple M3 Max (12 performance and 4 efficiency cores, 40-core
GPU) with collections of about a million vectors: SIFT1M for L2, L1 and L-infinity, GloVe-100 for cosine and
inner product, and the first 100,000 DBpedia OpenAI vectors (1,536 dimensions) for cosine and L2. For each
metric it takes the smallest threshold across those datasets, so the CPU gets only batch sizes where it
is clearly faster on every one (`benchmarks/exact_routing.py`, `benchmarks/results/exact_routing_2.3.1.txt`):

| Metric | Default | Queries per second at one query: CPU / GPU |
| --- | --- | --- |
| L2 | CPU below 5 queries, GPU from 5 | SIFT 230 / 150, DBpedia 193 / 140 |
| L1, L-infinity | CPU for single queries, GPU from 2 | SIFT 237 / 201 (L1), 225 / 194 (L-infinity) |
| Cosine | GPU always | GloVe 251 / 424, DBpedia 191 / 456 |
| Inner product | GPU always | GloVe 252 / 413 |

**Smaller collections favor the CPU for small batches.** On 200,000 vectors of 128 dimensions (the
quickstart notebook's), the CPU is faster for L2 up to 16 queries per batch, where the default sends every
batch from 2 to the GPU. If your collection is far from a million vectors, or your Mac is not an M3 Max,
tune.

**L1 and L-infinity go to the CPU for single queries only.** On SIFT1M the CPU leads at one query (L1: 237
per second against 201 on the GPU), the two are level from 2 to 4 queries, within the spread of
repeated runs, and the GPU is faster from 8 (1,548 against 1,407). A threshold moves only where the other device
is at least 10% faster, so the default keeps 2 queries and up on the GPU; on smaller collections the CPU wins more
batch sizes by a clear margin, and tuning finds them.

## How to tune

```python
import siann

profile = siann.tune(xb)                                # your base vectors; about a minute
print(profile)                                          # thresholds, and the measured rates
index = siann.Index(xb, "l2", profile=profile)         # one index
siann.use_profile(profile)                              # or every index in this process
profile.save("profile.json")                            # and siann.Profile.load("profile.json") later
```

- **Data:** `siann.tune(xb)` times both devices on all of your base vectors, since the crossover depends
  on the collection's size, with a sample of them as queries. Pass `xq=` to time with real queries.
- **What it measures:** `metrics=` (all five by default) at `batches=` (1 to 1,024 queries, doubling), with
  `k=10`. Ask only for the metrics you use: each takes its share of the budget. With `recall=`, it also
  builds an IVF calibrated to that recall (on `xq` if given) and measures its routes at 1 to 4,096
  queries.
- **Time:** `budget=60` seconds in all. Each batch size is timed on each device as the median of three
  calls after a warm-up call, which also compiles the GPU kernels for that shape; a tight budget cuts the
  repeats, not the batch sizes.
- **The threshold** for a metric moves from siann's default only where the other device was at least 10%
  faster: the GPU takes every batch from the smallest measured size from which it wins at every larger
  one, the CPU winning a size only by that margin, and between the sizes measured the default holds.
  Repeated runs differ by up to 15%, so a smaller difference is not acted on.
- **A latency budget:** `print(profile)` lists the measured queries per second of every path at each batch
  size, so you can see which batch sizes fit.
- **Applying it:** a profile takes effect only where you pass it, with `profile=` or
  `siann.use_profile`, so results never depend on a file you forgot about. `index.plan` names the profile
  and the threshold in use, and `index.route(batch)` says where a batch of that size goes.
- **Pinning a device:** `device="cpu"` or `"gpu"`, for an index or for one search, overrides any profile.
- **The GPU backend:** siann's default profile was measured with MLX. With `backend="torch"`, whose fixed cost
  per call is higher, tune with `siann.tune(xb, backend="torch")`.

To rerun the measurements behind siann's defaults, on your own copy of the datasets:

```sh
cd benchmarks
uv run --group bench python exact_routing.py    # exact search's default profile
uv run --group bench python ivf_routing.py      # approximate search's routes, by dataset
```
