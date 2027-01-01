"""Builds and executes examples/quickstart.ipynb (run: uv run --group dev python examples/make_quickstart.py)."""

from pathlib import Path

import nbformat
import nbformat.sign
from nbclient import NotebookClient

W = "https://en.wikipedia.org/wiki/"
GH = "https://github.com/vglazer/siann/blob/main/"


def md(text: str):
    return nbformat.v4.new_markdown_cell(text.strip())


def code(text: str):
    return nbformat.v4.new_code_cell(text.strip())


cells = [
    # 1. Setup
    md(f"""
# siann quickstart

siann is fast nearest-neighbor search on the CPU (Linux, macOS and Windows) and on Apple and NVIDIA GPUs (and exact
search on Google's TPUs), with few dependencies: exact search, an IVF and CAGRA graphs, with the same methods and neighbors on each, so an index you build on one
machine is searched on another, in Python or from Rust. It picks the method and, for each batch size, the device, by sensible defaults, or
from timings on your machine with `index.tune()`, and with a recall target it calibrates how deep to search on your data; `index.plan`
says what it chose.

The sections:

1. Setup: the metrics, and the data
2. Exact search
3. Approximate search: a recall target
4. Graphs
5. Where searches run: the CPU or the GPU, by batch size
6. Changing an index
7. Saving and loading
8. More options

Every number here is from the machine that ran this notebook; [BENCHMARKS]({GH}BENCHMARKS.md) has
measurements on real datasets.
"""),
    code("""
import time

import siann

import matplotlib.pyplot as plt
import numpy as np

NAMES = {"l2": "L2", "l1": "L1", "linf": "L-infinity", "cosine": "cosine", "ip": "inner product"}
siann.__version__
"""),
    md(f"""
## 1. Setup

**The metrics.** siann searches by five measures of nearness. Below, in two dimensions: 600 points, one
query (orange) and each metric's 25 nearest points to it (blue), inside the boundary that encloses them.

- [**L2**]({W}Euclidean_distance) (Euclidean): straight-line distance, a circle. The usual choice for
  coordinates that are comparable measurements.
- [**L1**]({W}Taxicab_geometry) (Manhattan): the sum of the coordinate differences, a diamond; less swayed
  by one outlying coordinate than L2.
- [**L-infinity**]({W}Chebyshev_distance) (Chebyshev): the largest coordinate difference, a square; a
  worst-case bound on every coordinate.
- [**Cosine**]({W}Cosine_similarity): direction only, a wedge from the origin. The usual choice for text
  and image embeddings.
- [**Inner product**]({W}Dot_product): direction *and* length, everything beyond a line; for embeddings
  trained to be compared this way.
"""),
    code("""
rng = np.random.default_rng(1)
pts = rng.standard_normal((600, 2), dtype=np.float32)
q = np.array([[0.9, 0.5]], dtype=np.float32)

fig, axes = plt.subplots(2, 3, figsize=(13, 8.6))
axes = axes.ravel()
axes[-1].axis("off")
for ax, metric in zip(axes, siann.METRICS):
    res = siann.Index(pts, metric, device="cpu").search(q, 25)
    near, kth = res.indices[0], res.scores[0, -1]
    ax.scatter(*pts.T, s=6, c="0.75")
    ax.scatter(*pts[near].T, s=14, c="tab:blue")
    ax.scatter(*q.T, s=110, c="tab:orange", edgecolors="black", linewidths=1, zorder=3)
    t = np.linspace(0, 2 * np.pi, 400)
    if metric == "l2":
        ax.plot(q[0, 0] + kth * np.cos(t), q[0, 1] + kth * np.sin(t), c="tab:blue", lw=1)
    elif metric == "l1":
        ax.plot(q[0, 0] + kth * np.array([1, 0, -1, 0, 1]), q[0, 1] + kth * np.array([0, 1, 0, -1, 0]), c="tab:blue", lw=1)
    elif metric == "linf":
        ax.plot(q[0, 0] + kth * np.array([1, -1, -1, 1, 1]), q[0, 1] + kth * np.array([1, 1, -1, -1, 1]), c="tab:blue", lw=1)
    elif metric == "cosine":
        a, w = np.arctan2(q[0, 1], q[0, 0]), np.arccos(np.clip(kth, -1, 1))
        for b in (a - w, a + w):
            ax.plot([0, 4 * np.cos(b)], [0, 4 * np.sin(b)], c="tab:blue", lw=1)
    else:   # the line q.x = kth, perpendicular to q
        u = q[0] / np.linalg.norm(q[0])
        base, along = u * kth / np.linalg.norm(q[0]), np.array([-u[1], u[0]])
        ax.plot(*np.array([base - 5 * along, base + 5 * along]).T, c="tab:blue", lw=1)
    ax.set_title(NAMES[metric])
    # the balls are small: zoom on the query; cosine and inner product regions run out from the origin
    span = 2.2 * kth if metric in ("l2", "l1", "linf") else 3.2
    cx, cy = (q[0] if metric in ("l2", "l1", "linf") else (0, 0))
    ax.set_xlim(cx - span, cx + span); ax.set_ylim(cy - span, cy + span)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
fig.tight_layout()
"""),
    md("""
**The data.** Real embeddings cluster, and vary along far fewer directions than they have dimensions. So the
rest of the notebook uses 200,000 vectors in 128 dimensions that vary along 16 directions, around 100 centers,
with a little noise in all 128, and 10,000 queries drawn the same way: data an IVF and a graph search much as
they search SIFT1M.
"""),
    code("""
w = rng.standard_normal((16, 128), dtype=np.float32)          # 16 directions in 128 dimensions
centers = 2 * rng.standard_normal((100, 16), dtype=np.float32)


def sample(n):
    z = centers[rng.integers(0, len(centers), n)] + rng.standard_normal((n, 16), dtype=np.float32)
    return z @ w + 0.1 * rng.standard_normal((n, 128), dtype=np.float32)


xb, xq = sample(200_000), sample(10_000)
xb.shape, xq.shape
"""),

    # 2. Exact search
    md("""
## 2. Exact search

`siann.Index(xb, metric)` builds an index; `index.search(xq, k)` returns each query's `k` nearest, best
first, as `indices` (int64) and `scores`. Without a recall target the search is exact. `index.plan` says
what siann chose and why.
"""),
    code("""
index = siann.Index(xb, metric="cosine")
res = index.search(xq[:1000], k=5)
print(res.indices[:2], res.scores[:2], sep="\\n")
print(index.plan)
"""),
    md("""
**Scores** are each metric's natural value: the distance for L2 (not squared), L1 and L-infinity, smallest
first; the similarity for cosine and inner product, largest first. Below they are checked against NumPy.

**Ground truth.** Approximate search is judged by its *recall*: the share of the true nearest neighbors it
finds. Exact search gives those true neighbors, here the 10 nearest of all 10,000 queries.
"""),
    code("""
exact = siann.Index(xb, "l2")
exact.search(xq, 10)                                   # the first call copies the vectors, compiles kernels
start = time.perf_counter()
res = exact.search(xq, 10)
truth = res.indices
print(f"true 10 nearest of {len(xq):,} queries among {len(xb):,}: {time.perf_counter() - start:.2f} s")
print("scores exact:", np.allclose(res.scores[:100], np.linalg.norm(xb[truth[:100]] - xq[:100, None], axis=2), rtol=1e-4))


def recall(found, truth):
    return np.mean([len(set(a) & set(b)) / truth.shape[1] for a, b in zip(found, truth)])
"""),

    # 3. Approximate search
    md(f"""
## 3. Approximate search

Approximate search compares each query with only some of the vectors, trading a little recall for a lot of
speed. siann has two methods for it, built side by side: an IVF, this section, and a graph, the next.

**The IVF** ([inverted file]({W}Inverted_index)) groups the vectors into *lists* by
[k-means]({W}K-means_clustering), one per cluster center (*centroid*). A search scans only the lists whose
centroids are nearest the query: *nprobe* of them. More lists find more true neighbors and take longer.

**A recall target** (`recall=0.95`: 95 of every 100 true neighbors found, on average) sets nprobe: siann
picks the smallest nprobe that reaches the target on a sample of queries (*calibration*). Here the sample is
1,000 of the queries (`calibration_queries=`); on the other 9,000 recall lands within a few thousandths of the
target, either way (calibrating on 1,000 queries carries that much sampling noise).
"""),
    code("""
approx = siann.Index(xb, "l2", recall=0.95, calibration_queries=xq[:1000])
rest, rest_truth = xq[1000:], truth[1000:]
print(approx.plan)
print(f"recall@10 on the other {len(rest):,} queries: {recall(approx.search(rest, 10).indices, rest_truth):.3f}")
"""),
    md("""
Approximate search pays most where exact search costs most: in large batches. Queries per second at each
batch size:
"""),
    code("""
def rate(fn, b):
    fn(rest[:b])                                       # warm-up: copies, kernels for this shape
    calls = max(1, 2000 // b) if b < 1000 else 3
    start = time.perf_counter()
    for c in range(calls):
        fn(rest[c * b:(c + 1) * b] if b < 1000 else rest[:b])
    return calls * b / (time.perf_counter() - start)


sizes = [1, 10, 100, 1000, 9000]
exact_rate = [rate(lambda q: exact.search(q, 10), b) for b in sizes]
approx_rate = [rate(lambda q: approx.search(q, 10), b) for b in sizes]
fig, ax = plt.subplots(figsize=(6, 3.6))
ax.plot(sizes, exact_rate, marker="o", label="exact")
ax.plot(sizes, approx_rate, marker="o", label="recall 0.95")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("queries per batch"); ax.set_ylabel("queries per second"); ax.legend()
fig.tight_layout()
"""),
    md("""
**The trade-off.** `search(..., nprobe=)` overrides the calibrated nprobe for one search. Below, recall
against speed for 9,000 queries as nprobe doubles from 1 to 128: recall climbs towards 1 and speed falls
towards exact search's (red). The calibrated nprobe, ringed, is the fewest lists that reach the target.
"""),
    code("""
curve = []
for p in (1, 2, 4, 8, 16, 32, 64, 128):
    approx.search(rest, 10, nprobe=p)
    start = time.perf_counter()
    found = approx.search(rest, 10, nprobe=p).indices
    curve.append((recall(found, rest_truth), len(rest) / (time.perf_counter() - start), p))
fig, ax = plt.subplots(figsize=(7, 4.2))
ax.plot([r for r, _, _ in curve], [s for _, s, _ in curve], marker="o", c="tab:blue", label="IVF, by nprobe")
for r, s, p in curve:
    ax.annotate(f"nprobe {p}", (r, s), textcoords="offset points", xytext=(-8, 2), ha="right", fontsize=8,
                color="tab:blue")
calibrated = [c for c in curve if c[2] == approx.nprobe]
if calibrated:
    ax.scatter([calibrated[0][0]], [calibrated[0][1]], s=260, facecolors="none", edgecolors="tab:orange",
               linewidths=2.5, zorder=3, label=f"calibrated to recall 0.95 (nprobe {approx.nprobe})")
ax.axhline(exact_rate[-1], color="tab:red", linestyle="--", linewidth=1)
ax.scatter([1.0], [exact_rate[-1]], marker="s", s=90, c="tab:red", zorder=3, label="exact search")
ax.set_yscale("log"); ax.set_xlabel("recall@10"); ax.set_ylabel("queries per second, batch of 9,000")
ax.legend(loc="center left"); fig.tight_layout()
"""),
    md(f"""
**Which queries to calibrate on.** Without `calibration_queries=`, siann calibrates on 1,000 of the index's
own vectors, and the target holds for queries like them. Real queries often differ: on SIFT1M, calibrating on
its own vectors misses the target, and on Music-100 it scans five times the lists needed. Pass a sample of
real queries, or call `index.calibrate(queries)` later
([TUNING]({GH}TUNING.md#calibration-meeting-the-recall-target-on-your-queries)).
"""),

    # 4. Graphs
    md("""
## 4. Graphs

**A graph index** links each vector to some of its near neighbors. A search starts at a few vectors and keeps
stepping to whichever linked vector is nearer the query, holding on to the best few it has seen (the search's
*width*): wider finds more true neighbors and takes longer. A query touches far fewer vectors than an IVF scans.

- **HNSW** (FAISS's graph index, on the CPU) is layered like a road map: a few long links on top cross the
  collection in a few steps, and each level below refines with shorter ones.
- **CAGRA** (the graph siann builds) has one level. Every vector has the same number of links (64 by default), chosen to point in
  different directions and each given a return link, so that the graph neither tangles in clusters nor leaves a
  vector hard to reach. A search starts from many vectors at once; with every vector linked alike, a GPU searches
  thousands of queries at once, and on the CPU it searches as fast as HNSW does.

With a recall target, siann builds a graph beside the IVF, for every metric, and calibrates its width to the
target on each device, as it calibrates nprobe. The index above has one; batches go through it where siann's
defaults say it is faster, and `path=` (or `ef=`, the graph's width, as `nprobe=` is the IVF's) chooses for one
search. Below, both methods on the CPU, in batches of 100:
"""),
    code("""
def rate_on(fn, q, b=100):
    fn(q[:b])
    start = time.perf_counter()
    for s in range(0, len(q), b):
        fn(q[s:s + b])
    return len(q) / (time.perf_counter() - start)


print(next(line.strip() for line in str(approx.plan).splitlines() if "graph index" in line))
for label, path in (("graph", "cpu-graph"), (f"IVF (nprobe {approx.nprobe})", "cpu-query")):
    print(f"{label}: recall@10 {recall(approx.search(rest, 10, path=path).indices, rest_truth):.3f}, "
          f"{rate_on(lambda q, path=path: approx.search(q, 10, path=path), rest):,.0f} queries per second")
"""),
    md("""
Both land within a few thousandths of the target. They find different neighbors, each calibrated to the target
on its own, so results can depend on the batch size's route; the plan says so.

**Stopping each search when it is done.** One width serves every query, and it is set by the hardest; easier
queries need far less. A graph search can also stop on its own evidence: *distance-based termination* stops once
the next candidate lies well beyond the 10th nearest found, *rank-based termination* once a number of expansions in
a row have put nothing among the nearest found, down to some rank (the published rules, Adaptive Beam Search,
Patience in Proximity, KBest's and Terminus among them, are settings of these two). By default (`stop="auto"`)
calibration tries distance-based termination and keeps it where it saves at least a tenth of the distances (a
quarter where the search reads bytes, whose distances are cheap), and tries rank-based termination only where it
saves less or cannot apply (the inner product); `stop=` names one (`"distance"`, `"rank"`), or both together
(`"both"`), instead. Each
reaches the target; the distances a query computes (`index.graph_stats`) show what each saves on this data:
"""),
    code("""
def rule_words(ix):                     # the rule the CPU search applies, as calibration kept it (index.stop)
    names = {"distance": "distance-based termination", "rank": "rank-based termination", "both": "both rules"}
    s = ix.stop
    if s is None or s["choice"] == "none":
        return "the width alone"
    if s["rule"] != "none":
        return names[s["rule"]]
    asked = names.get(s["choice"], "early termination")
    return f"{asked} not kept: the width alone"


for stop in ("none", "distance", "rank", "both", "auto"):
    ix = siann.Index(xb, "l2", recall=0.95, calibration_queries=xq[:1000], kind="graph", stop=stop,
                     graph_knn_scan="cpu")   # a named scan: the same graph every time, so only the rule differs
    print(f"stop={stop!r}: recall@10 {recall(ix.search(rest, 10, path='cpu-graph').indices, rest_truth):.3f}, "
          f"{ix.graph_stats(rest[:2000], 10).distances.mean():,.0f} distances per query; {rule_words(ix)}")
"""),
    md("""
On this data each search is short, so there is little to save, and `stop="auto"` keeps neither. The rules pay where
queries differ most in how much search they need: on GloVe word vectors, Adaptive Beam Search computes 36% fewer
distances at the same recall and searches 1.5 times as fast ([Implementation]({GH}IMPLEMENTATION.md)).
"""),
    md("""

**Where a graph fails.** On tight clusters far apart, each cluster links only to itself, and a search reaches
only the clusters it starts in. siann measures that when it builds the graph and declines it, the plan saying
why. To keep it anyway, to study it or to search it at whatever recall it reaches, pass
`require_recall=False` with `kind="graph"` (every batch through the graph): `index.graph_recall` gives the
recall@10 it reached, on the CPU and on the GPU.
"""),
    code("""
far = rng.standard_normal((1000, 128), dtype=np.float32)          # 1,000 tight clusters, far apart
t_xb, t_xq = (far[rng.integers(0, 1000, n)] + 0.3 * rng.standard_normal((n, 128), dtype=np.float32)
              for n in (200_000, 2_000))
t_truth = siann.Index(t_xb, "l2").search(t_xq[1000:], 10).indices
declined = siann.Index(t_xb, "l2", recall=0.95, calibration_queries=t_xq[:1000])
print(next(line.strip() for line in str(declined.plan).splitlines() if "graph" in line))
kept = siann.Index(t_xb, "l2", recall=0.95, calibration_queries=t_xq[:1000], kind="graph", require_recall=False)
print(f"kept: recall@10 {kept.graph_recall['cpu']:.3f} on the calibration sample, "
      f"{recall(kept.search(t_xq[1000:], 10).indices, t_truth):.3f} on other queries, against the target 0.95")
"""),
    md("""
**Any metric.** siann's graphs serve L1 and L-infinity too. Below, an L1 graph index over 100,000 Gaussian
vectors in 16 dimensions (`kind="graph"`: every batch through the graph), and the IVF beside it:
"""),
    code("""
g_xb = rng.standard_normal((100_000, 16), dtype=np.float32)
g_xq = rng.standard_normal((2_000, 16), dtype=np.float32)
l1 = siann.Index(g_xb, "l1", recall=0.95, calibration_queries=g_xq[:1000], kind="graph")
g_rest = g_xq[1000:]
l1_truth = siann.Index(g_xb, "l1").search(g_rest, 10).indices
print(f"graph: recall@10 {recall(l1.search(g_rest, 10).indices, l1_truth):.3f}, "
      f"{rate_on(lambda q: l1.search(q, 10), g_rest):,.0f} queries per second")
print(f"IVF (nprobe {l1.nprobe}): recall@10 {recall(l1.search(g_rest, 10, nprobe=l1.nprobe).indices, l1_truth):.3f}, "
      f"{rate_on(lambda q: l1.search(q, 10, nprobe=l1.nprobe), g_rest):,.0f} queries per second")
"""),
    md(f"""
Random vectors give neither method structure to exploit; on real data the graph pulls ahead: by L1 on SIFT1M,
6.2 times the IVF at recall 0.95 ([BENCHMARKS]({GH}IMPLEMENTATION.md#graph-approximate-search)).

On a GPU siann searches the graph with its own kernel (Metal on Apple's GPU, Triton on NVIDIA GPUs), its width
calibrated to the target as the CPU's is:
"""),
    code("""
if siann.gpu_available():
    print(next(line.strip() for line in str(l1.plan).splitlines() if "graph index" in line))
    print(f"graph on the GPU: recall@10 {recall(l1.search(g_rest, 10, device='gpu').indices, l1_truth):.3f}")
"""),
    md(f"""
siann needs no other library for graphs. Optional plug-ins can build them faster on a GPU
([PLUGINS]({GH}PLUGINS.md)); `graph_builder=` and `graph_search=` choose who builds and who searches, and
`siann.Index.from_cagra(path, metric, recall=...)` imports a graph a plug-in built and saved on its own.
"""),
    md("""
A graph NVIDIA's cuVS built on a GPU can also be studied on any machine as cuVS built it: `siann.read_cagra` reads
it, every edge kept, without cuVS. The repository has a small one, built by cuVS on a T4: 2,000 Gaussian vectors of
32 dimensions, with cuVS's default 64 edges per node.
"""),
    code("""
from pathlib import Path

name = "python/tests/cuvs_files/fixture_sqeuclidean_default_data.cagra"
path = next((p for p in (Path(name), Path("..") / name) if p.exists()), None)  # from the repository or examples/
if path is None:
    print("this cell reads", name, "from a clone of siann's repository")
else:
    g = siann.read_cagra(path)
    print(f"cuVS's graph as built: {len(g.links):,} nodes, {g.degree} edges each, by {g.metric}; "
          f"vectors {g.vectors.shape}")
    imported = siann.Index.from_cagra(path, "l2", recall=0.9)
    print("as a siann index:", next(ln.strip() for ln in str(imported.plan).splitlines() if "graph index" in ln))
"""),

    md(f"""
siann also searches **HNSW graphs FAISS built** (`siann.Index.from_hnsw`, from a file `faiss.write_index` wrote, or
a `faiss.IndexHNSWFlat` in memory): each query descends HNSW's upper layers as HNSW does, then siann's search runs
on layer 0, with the early-termination rules FAISS's search does not have. At the same width it finds what FAISS's
own search finds. siann reads FAISS's files itself, so a file needs no FAISS. The repository has a small one, built
by FAISS over the same 2,000 vectors, with FAISS's own search of it at width 24
([PLUGINS]({GH}PLUGINS.md#hnsw-graphs-faiss-built)).
"""),
    code("""
name = "python/tests/faiss_files/hnsw_l2.faiss"
path = next((p for p in (Path(name), Path("..") / name) if p.exists()), None)  # from the repository or examples/
if path is None:
    print("this cell reads", name, "from a clone of siann's repository")
else:
    faiss_found = np.load(path.with_name("hnsw_search.npz"))                    # FAISS's own search of it
    queries = faiss_found["queries"]
    from_faiss = siann.Index.from_hnsw(path, "l2", recall=0.95, calibration_queries=queries[:200])
    print(next(ln.strip() for ln in str(from_faiss.plan).splitlines() if "graph index" in ln))
    stats = from_faiss.graph_stats(queries, 10, ef=24, stop="none")            # siann's search, 24 wide, no rule
    same = np.mean([np.array_equal(a, b) for a, b in zip(stats.indices, faiss_found["l2_ids24"])])
    print(f"width 24: siann's results equal FAISS's for {same:.1%} of the queries")
"""),
    md("""
**End to end, on real data: a graph FAISS built, tuned and searched by siann.** On NYTimes-256 (290,000 news article
vectors by cosine, from [ann-benchmarks](https://github.com/erikbern/ann-benchmarks); a 301 MB download), FAISS builds
an HNSW graph (M 32, as FAISS users tune it); `Index.from_hnsw` imports it and calibrates it to recall 0.95 on 1,000 of
the queries, keeping the early-termination rule that pays (`index.stop` says which, on the CPU and on the GPU).
Calibration also records the width that reaches the target without a rule, `index.stop["ef_alone"]`: a search with
`stop="none", ef=index.stop["ef_alone"]` is the same graph as calibrated without one, the fair comparison at the same
recall (`stop="none"` alone keeps the rule's width, a cap wider than that; on the GPU the rules are tuned at its own
width, so `stop="none"` is the fair comparison there). Both then search 2,000 other queries, one at a time on the
CPU and as one batch on the GPU (Metal on a Mac, Triton on NVIDIA), interleaved. On an M3 Max, calibration kept
Adaptive Beam Search on both; at recall 0.948 against the width alone's 0.950, single queries ran 1.9-2.0 times as
fast on the CPU and the batch 1.7-1.8 times on the GPU (three runs). The cell needs FAISS and
h5py (`pip install faiss-cpu h5py`) and runs in about a minute once the file is downloaded; set `NYTIMES = True`.
FAISS builds in a process of its own: its OpenMP runtime and PyTorch's cannot share one on macOS.
"""),
    code("""
import statistics
import subprocess
import sys
import tempfile
import urllib.request

NYTIMES = False                                    # True: downloads 301 MB once, then runs in about a minute
if not NYTIMES:
    print("set NYTIMES = True to run this cell (it needs faiss-cpu and h5py)")
else:
    import h5py

    folder = next((p for p in (Path("data"), Path("..") / "data") if p.is_dir()), Path("data"))
    folder.mkdir(exist_ok=True)
    file = folder / "nytimes-256-angular.hdf5"
    if not file.exists():
        urllib.request.urlretrieve("http://ann-benchmarks.com/nytimes-256-angular.hdf5", file)
    with h5py.File(file, "r") as f:
        base, queries = np.asarray(f["train"], np.float32), np.asarray(f["test"], np.float32)
    base, queries = base[np.linalg.norm(base, axis=1) > 0], queries[np.linalg.norm(queries, axis=1) > 0]
    base /= np.linalg.norm(base, axis=1, keepdims=True)          # cosine: unit vectors, by inner product in FAISS
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)
    calibration, held_out = queries[:1000], queries[1000:3000]

    build = '''
import sys, numpy as np, faiss
x = np.load(sys.argv[1])
f = faiss.IndexHNSWFlat(x.shape[1], 32, faiss.METRIC_INNER_PRODUCT)
f.hnsw.efConstruction = 200
f.add(x)
faiss.write_index(f, sys.argv[2])
'''
    with tempfile.TemporaryDirectory() as tmp:                    # the vectors for FAISS, and its graph
        work = Path(tmp)
        np.save(work / "base.npy", base)
        t = time.perf_counter()
        subprocess.run([sys.executable, "-c", build, str(work / "base.npy"), str(work / "nytimes.faiss")], check=True)
        print(f"FAISS built its HNSW graph in {time.perf_counter() - t:.0f} s")
        tuned = siann.Index.from_hnsw(work / "nytimes.faiss", "cosine", recall=0.95, calibration_queries=calibration)
    s = tuned.stop
    print(f"rule kept: CPU {s['rule']} (width {s['ef']}, a cap; {s['ef_alone']} without a rule) / GPU",
          (s["gpu"] or {}).get("rule"))
    alone = {"stop": "none", "ef": s["ef_alone"]}                 # the width calibrated without a rule
    truth = siann.Index(base, "cosine").search(held_out, 10).indices
    for name, kw in (("with the rule", {}), ("width alone", alone)):
        found = tuned.search(held_out, 10, device="cpu", **kw).indices
        print(f"{name}: held-out recall@10 {recall(found, truth):.3f}")

    runs = {("cpu", "rule"): lambda q: [tuned.search(r[None], 10, device="cpu") for r in q[:300]],
            ("cpu", "alone"): lambda q: [tuned.search(r[None], 10, device="cpu", **alone) for r in q[:300]]}
    if siann.gpu_available():
        runs[("gpu", "rule")] = lambda q: tuned.search(q, 10, device="gpu")
        runs[("gpu", "alone")] = lambda q: tuned.search(q, 10, device="gpu", stop="none")
    for run in runs.values():
        run(held_out[:50])                                        # first calls compile and warm up
    rates = {key: [] for key in runs}
    rng = np.random.default_rng(0)
    for r in range(7):                                            # interleaved: every run each round, order reversed
        qs = held_out[rng.permutation(len(held_out))]
        for key in (list(runs) if r % 2 == 0 else list(runs)[::-1]):
            t = time.perf_counter()
            runs[key](qs)
            rates[key].append((300 if key[0] == "cpu" else len(qs)) / (time.perf_counter() - t))
    for dev, what in (("cpu", "one query at a time on the CPU"), ("gpu", "a batch of 2,000 on the GPU")):
        if (dev, "rule") in rates:
            rule, base_rate = statistics.median(rates[(dev, "rule")]), statistics.median(rates[(dev, "alone")])
            print(f"{what}: {rule:,.0f} queries/s with the rule, {base_rate:,.0f} without: x{rule / base_rate:.2f}")
"""),
    md(f"""
A graph carries between the libraries through siann: `index.to_hnsw(path)` writes FAISS's format
(`faiss.read_index` reads it; a CAGRA graph as FAISS's `IndexHNSWCagra`), `index.to_cagra(path)` cuVS's
(`cuvs.neighbors.cagra.load` reads it; an HNSW graph's layer 0). The graph and the vectors travel; siann's calibrated
width becomes FAISS's `efSearch`; the early-termination rules do not travel, since neither library has them
([PLUGINS]({GH}PLUGINS.md#carrying-graphs-between-libraries)). Below, the cuVS graph above goes to FAISS's format and
FAISS's graph to cuVS's, each read back.
"""),
    code("""
import tempfile

if path is None:
    print("this cell uses the two graphs above, read from a clone of siann's repository")
else:
    with tempfile.TemporaryDirectory() as tmp:
        wrote = imported.to_hnsw(Path(tmp) / "from_cuvs.faiss")
        print("cuVS -> FAISS:", {k: v for k, v in wrote.items() if k != "path"})
        back = siann.Index.from_hnsw(Path(tmp) / "from_cuvs.faiss", "l2", recall=0.9)
        print("  read back:", next(ln.strip() for ln in str(back.plan).splitlines() if "graph index" in ln))
        wrote = from_faiss.to_cagra(Path(tmp) / "from_faiss.cagra")
        print("FAISS -> cuVS:", {k: v for k, v in wrote.items() if k != "path"})
        g2 = siann.read_cagra(Path(tmp) / "from_faiss.cagra")
        print(f"  read back: {len(g2.links):,} nodes, {g2.degree} edges each, by {g2.metric}")
"""),

    # 5. Where searches run
    md("""
## 5. Where searches run: the CPU or the GPU, by batch size

A GPU call has a fixed cost that a large batch spreads thin, so the CPU wins small batches and the GPU large
ones; where they cross depends on the metric, the method, the data and the machine. siann routes each batch size
by defaults that time nothing: the CPU for single queries and small batches, the GPU for large ones, the graph
wherever there is one; the plan's routing line says so. `index.tune()` (or `tune=True` at the build) times every
path (each method on each device) on this machine, at batch sizes from 1 to 4,096, and routes each size to the
fastest; first it times two choices of how the CPU searches: the threads and pieces of a single query split over
threads, and the batch size from which exact search goes through the BLAS. The plan then says what was measured:
"""),
    code("""
def routing(ix):
    return next(line.strip() for line in str(ix.plan).splitlines() if line.lstrip().startswith("routing"))


print(routing(approx))
approx.tune()
print(routing(approx))
"""),
    md("""
`device="cpu"` or `device="gpu"` overrides the routes, for an index or for one search; both return the same
neighbors. `path=` goes further and chooses the device and the method for one search, whatever the batch size;
`index.paths` lists them:
"""),
    code("""
print(approx.paths)
for p in ("cpu-graph", "cpu-list", "gpu-graph" if "gpu-graph" in approx.paths else "cpu-query"):
    print(f"{p}: recall@10 {recall(approx.search(rest, 10, path=p).indices, rest_truth):.3f}, "
          f"{rate_on(lambda q, p=p: approx.search(q, 10, path=p), rest):,.0f} queries per second in batches of 100")
"""),
    md("""
Below, exact search on each device by batch size, for every metric. L1 and L-infinity have no
matrix-multiply form, so the GPU's lead is largest there.
"""),
    code("""
devices = ["cpu", "gpu"] if siann.gpu_available() else ["cpu"]
batches = [1, 10, 100, 1000, 10_000]
speed = {}
for metric in siann.METRICS:
    idx = siann.Index(xb, metric)
    for device in devices:
        for b in batches:
            idx.search(xq[:b], 10, device=device)      # the first call copies the vectors, compiles kernels
            start = time.perf_counter()
            idx.search(xq[:b], 10, device=device)
            speed[metric, device, b] = b / (time.perf_counter() - start)

fig, axes = plt.subplots(1, 5, figsize=(17, 3.4), sharey=True)
for ax, metric in zip(axes, siann.METRICS):
    for device in devices:
        ax.plot(batches, [speed[metric, device, b] for b in batches], marker="o", label=device.upper())
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("queries per batch"); ax.set_title(NAMES[metric])
axes[0].set_ylabel("queries per second"); axes[0].legend()
fig.tight_layout()
"""),
    md("""
**Exact search's device** comes from a threshold batch size per metric, from which a search goes to the GPU:
siann's default, measured on an Apple M3 Max with about a million vectors, until `index.tune()` measures this
machine, as it measures an approximate index's routes. `index.route(batch)` says where a batch goes.
"""),
    code("""
def gpu_line(ix):
    return next(line.strip() for line in str(ix.plan).splitlines() if "GPU found" in line)


print(gpu_line(exact))
exact.tune()
print(gpu_line(exact))
{b: exact.route(b) for b in (1, 8, 64, 1000)}
"""),

    # 6. Changing an index
    md("""
## 6. Changing an index

`index.add(x)` adds vectors and returns their ids (row numbers, unless `add(x, ids=...)` names them).
Added vectors are searched exactly until 10,000 of them (or 1% of the index) have gathered; then they are
merged in, and an approximate index recalibrates so that the target keeps holding. Here, an index of the
first 150,000 vectors gets the other 50,000; their ids are their rows in `xb`, so the truth above applies.
"""),
    code("""
growing = siann.Index(xb[:150_000], "l2", recall=0.95, calibration_queries=xq[:1000])
for s in range(150_000, 200_000, 10_000):
    ids = growing.add(xb[s:s + 10_000])
print(f"ids of the last batch: {ids[0]:,} to {ids[-1]:,}; the index holds {growing.n:,}")
print(f"recall@10 on the other {len(rest):,} queries: {recall(growing.search(rest, 10).indices, rest_truth):.3f}")
"""),
    md("""
**Re-clustering.** Added vectors go to the list of their nearest centroid, and the centroids stay. Vectors
from regions the centroids never saw crowd into a few lists, which slows searches, so once the largest list
has doubled against the mean (or the index has doubled), siann clusters again, and the plan says why. Here,
30,000 vectors from 20 new centers; `index.recluster()` does the same when you choose.

**Removing** by id: removed vectors are never returned. Vectors added with your own ids are found by them.
"""),
    code("""
elsewhere = ((3 + rng.standard_normal((20, 128), dtype=np.float32))[rng.integers(0, 20, 30_000)]
             + 0.3 * rng.standard_normal((30_000, 128), dtype=np.float32))
for s in range(0, 30_000, 10_000):
    growing.add(elsewhere[s:s + 10_000])
print("\\n".join(line.strip() for line in str(growing.plan).splitlines() if "merged" in line or "clustered" in line))

near = growing.search(xq[:1], 3).indices[0]
growing.remove(near)
print(f"removed {near}; the nearest now: {growing.search(xq[:1], 3).indices[0]}")
mine = growing.add(xq[:2], ids=[10**9, 10**9 + 1])
print(f"added with ids {mine}: the nearest to the first query is {growing.search(xq[:1], 1).indices[0, 0]:,}")
"""),
    md("""
**A graph grows with its index.** At a merge the added vectors are linked into the graph, each by the links
siann's build would have chosen, without rebuilding it; the graph is rebuilt only after removals, or when the
index re-clusters (it doubled, or its lists grew lopsided). Here, the L1 graph index of section 4 grows by
10,000 vectors, one merge:
"""),
    code("""
g_more = rng.standard_normal((10_000, 16), dtype=np.float32)
start = time.perf_counter()
l1.add(g_more)
print(f"added 10,000 in {time.perf_counter() - start:.2f} s ({l1.kind}, {l1.n:,} vectors)")
print(next(line.strip() for line in str(l1.plan).splitlines() if "graph index" in line))
grown_truth = siann.Index(np.concatenate([g_xb, g_more]), "l1").search(g_rest, 10).indices
print(f"graph: recall@10 {recall(l1.search(g_rest, 10).indices, grown_truth):.3f}")
"""),
    md("""
**Threads.** An index can be searched from several threads at once, and changed while it is searched: each
search sees the index as it was when it began. Here, four threads search while the main thread adds:
"""),
    code("""
from concurrent.futures import ThreadPoolExecutor


def search_many(t):
    return [growing.search(xq[i:i + 1], 10).indices for i in range(t * 100, t * 100 + 100)]


with ThreadPoolExecutor(4) as pool:
    searches = [pool.submit(search_many, t) for t in range(4)]
    for s in range(0, 5_000, 500):
        growing.add(elsewhere[s:s + 500] + 0.1)
    answered = sum(len(f.result()) for f in searches)
print(f"{answered} searches answered while 5,000 vectors were added; the index holds {growing.n:,}")
"""),
    md("""
**Starting empty.** An index can start from an array of shape (0, d) and grow by `add`. With a recall target,
siann chooses between an IVF and exact search at the first merge, and again each time an index that kept
exact search has doubled. It calibrates on its own vectors until `index.calibrate(queries)` gives it real
ones, which later merges keep using.
"""),
    code("""
empty = siann.Index(np.empty((0, 128), np.float32), "l2", recall=0.95)
for s in range(0, len(xb), 40_000):
    empty.add(xb[s:s + 40_000])
print(f"grew to {empty.n:,} vectors: {empty.kind}, nprobe {empty.nprobe}, "
      f"recall@10 {recall(empty.search(rest, 10).indices, rest_truth):.3f}")
empty.calibrate(xq[:1000])
print(f"calibrated on 1,000 real queries: nprobe {empty.nprobe}, "
      f"recall@10 {recall(empty.search(rest, 10).indices, rest_truth):.3f}")
"""),

    # 7. Saving and loading
    md("""
## 7. Saving and loading

`index.save(path)` writes everything the index built (vectors, lists, graph, calibration, routes),
merging pending additions first and keeping the ids. `siann.Index.load(path)` reads it back without
rebuilding, as it was saved, and returns the same neighbors: its calibration, which depends only on the data, and
its routes and the CPU's choices, which depend on the machine. The plan names the machine they were measured on;
on another, `index.tune()` measures that one.

The same file can be served from a Rust service, with no Python, through the
[siann crate](https://crates.io/crates/siann): it is the engine this notebook's CPU searches have been running all
along, so it finds the same neighbors.
"""),
    code("""
import os
import tempfile

path = os.path.join(tempfile.mkdtemp(), "approx.siann")
start = time.perf_counter()
approx.save(path)
loaded = siann.Index.load(path)
print(f"saved and loaded in {time.perf_counter() - start:.2f} s ({os.path.getsize(path) / 1e6:.0f} MB)")
print("same neighbors:", (loaded.search(rest, 10).indices == approx.search(rest, 10).indices).all())
print(routing(loaded))
"""),

    # 8. More options
    md("""
## 8. More options

- **PyTorch instead of MLX.** siann's GPU kernels run on MLX or on PyTorch's MPS backend: the same Metal
  code, the same neighbors. `backend="torch"` runs every GPU step through PyTorch, without importing MLX, for
  programs that already use it (`pip install siann[torch]`). On a machine with an NVIDIA GPU, the same
  `backend="torch"` runs exact search, the IVF and graph search there, through siann's Triton kernels. On a Google
  Cloud TPU VM, with `pip install "siann[tpu]"`, the same `backend="torch"` runs exact search on the TPU, through
  siann's Pallas kernel; the rest stays on the CPU.
- **Memory.** On Apple silicon the GPU's memory is the machine's. siann splits each GPU search to stay within
  a budget (4 GB, or a quarter of what the GPU can use on smaller machines), which never changes the results,
  and keeps an index too large for the GPU on the CPU. The plan's memory line says which.
- **Fewer than k.** Asking for more neighbors than there are vectors returns all of them, then `-1` with the
  metric's worst score (infinity for a distance, minus infinity for a similarity). A neighbor is never made up.
- **Refusals.** siann searches dense vectors: a sparse matrix is refused with an explanation, not converted.
"""),
    code("""
import scipy.sparse

try:
    on_torch = siann.Index(xb, "l2", backend="torch")
    found = on_torch.search(xq[:100], 10, device="gpu").indices
    print("PyTorch's GPU and the CPU agree:", (found == on_torch.search(xq[:100], 10, device="cpu").indices).all())
except RuntimeError as e:
    print(e)

print(next(line.strip() for line in str(index.plan).splitlines()
           if line.lstrip().startswith(("memory:", "GPU found, but", "no GPU"))))

print(siann.Index(xb[:3], "l2").search(xq[:1], k=5))

try:
    siann.Index(scipy.sparse.random(100, 20, density=0.1, format="csr"), "ip")
except NotImplementedError as e:
    print("NotImplementedError:", e)
"""),
]


def main() -> None:
    nb = nbformat.v4.new_notebook(cells=cells, metadata={"kernelspec": {
        "name": "python3", "display_name": "Python 3 (ipykernel)", "language": "python"}})
    NotebookClient(nb, timeout=900, kernel_name="python3").execute()
    nbformat.sign.NotebookNotary().sign(nb)
    out = Path(__file__).with_name("quickstart.ipynb")
    nbformat.write(nb, out)
    print(out, f"{out.stat().st_size // 1024} KB")


if __name__ == "__main__":
    main()
