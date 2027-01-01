"""Benchmark scripts that time candidates time them together (benchmarks/timing.py's ``interleaved``): rounds,
every candidate in each, the order reversed every other round, the same inputs for every candidate within a round.
Timed one after another, candidates have been decided by drift, by caches the previous one warmed and by which
queries each got.

A script under benchmarks/ that times anything either calls ``interleaved`` or is listed below with why it does
not: a single measurement, a comparison written before ``interleaved`` (that list only shrinks: a script
converted leaves it, the test failing on an entry that has become stale; a new script is not added to it), or one
that interleaves another way."""
import re
from pathlib import Path

import pytest

BENCHMARKS = Path(__file__).resolve().parents[2] / "benchmarks"

TIMES = re.compile(r"perf_counter|time\.time\(|time\.monotonic|\btimeit\b|\bthroughput\(")
INTERLEAVED = re.compile(r"\binterleaved\(")

# One measurement: nothing compared, so nothing to interleave.
SINGLE = {
    "build_memory.py": "memory by phase over one build; the clock only places the samples",
    "cuvs_export.py": "builds cuVS graphs and saves them; times the download and the builds for the log",
    "cuvs_graphs.py": "builds cuVS's graphs of cagra-structure's datasets; times the download and the builds for the log",
    "gpu_timeout_check.py": "checks that a GPU timeout is retried; the times are for the log",
    "graph_optimize_time.py": "one function's time, with a fingerprint of its output",
    "notebook_cells.py": "writes cells that report their own duration; compares nothing",
    "nvidia_gpu_check.py": "checks the GPU search's correctness; a width's time only for the log",
    "kernel_coverage.py": "checks every kernel's correctness against a reference; a unit's time only for the log and its limit",
    "notebook_run.py": "runs a notebook's commands, its clock only for their heartbeat; compares nothing",
    "lsh_l1.py": "recall against the share re-ranked; the exact scan's time only as a reference",
    "add_remove.py": "the cost of each change to an index (adding, removing, searching after), one at a time",
    "rules_calibration_check.py": "held-out recall with each rule; the build's time only for the log",
}

# Comparisons written before timing.interleaved: their numbers predate the rule; convert before rerunning them.
NOT_CONVERTED = {
    "backends.py": "each backend's built-in exact search against FAISS's and siann's kernels",
    "blas_l2.py": "BLAS products ranked in Rust against FAISS",
    "builtin_ivf.py": "built-in-operations IVF against siann's kernels",
    "cagra_scenario.py": "an imported cuVS graph searched by siann's paths",
    "choice_bench.py": "siann's choices against the best of each lever",
    "coarse_blas.py": "BLAS coarse step against the per-query Rust one",
    "compile_cost.py": "first call at a batch size against repeated calls",
    "cpu_blas.py": "siann's Rust kernel, NumPy's BLAS and a linked BLAS",
    "cpu_small_batch.py": "the Rust exact kernel by metric and batch size",
    "cuvs_probe.py": "cuVS's searches against siann's on an NVIDIA GPU",
    "drift.py": "an IVF with inserts against one retrained",
    "exact.py": "MLX exact search against FAISS's flat index",
    "faiss_blas.py": "FAISS's flat search at two BLAS thresholds",
    "faiss_metal.py": "FAISS's Metal backend against its CPU",
    "gpu_chunks.py": "a GPU batch in chunks against in one call",
    "gpu_width_cost.py": "the GPU graph search by width",
    "graph_build.py": "siann's graph build against cuVS's",
    "graph_entries.py": "the CPU graph search by number of entry vectors",
    "graph_extend.py": "a graph extended against a rebuild",
    "graph_import.py": "an imported graph as built, pruned and rebuilt",
    "grow.py": "an index grown from empty against one built at once",
    "index_recall.py": "an index's speed on each path it routes to",
    "index_routing_ab.py": "measured routing against fixed thresholds (alternates the two itself)",
    "ip_lists.py": "inner-product lists assigned two ways",
    "ivf_cpu.py": "the Rust IVF against FAISS's IVF and HNSW",
    "ivf_gpu.py": "the GPU IVF against exact search",
    "ivf_torch.py": "the PyTorch GPU IVF by nprobe, for ivf_cpu.py's table",
    "jax_probe.py": "JAX built-in operations against a Pallas kernel",
    "metal_graph.py": "siann's Metal graph search on its own graph",
    "numpy_gemm.py": "NumPy's BLAS against a Rust multiply",
    "profile_l2.py": "the parts of exact L2 in MLX and PyTorch",
    "search_overhead.py": "Index.search against its parts",
    "threads.py": "one index searched from 1 and 4 threads",
    "torch_select_ab.py": "PyTorch IVF selection settings against earlier ones",
    "tpu_probe.py": "PyTorch top-k variants on a TPU",
    "tpu_select_probe.py": "a Pallas selection against JAX's top-k",
    "triton_graph_probe.py": "a Triton graph search against exact search and the CPU graph",
    "triton_probe.py": "Triton exact-search kernels",
}

# Interleaved, but not by calling timing.interleaved here.
OTHERWISE = {
    "degree_cost.py": "by hand, as interleaved does: each build in a process of its own, for its memory peak",
    "nvidia_cuvs.py": "through nvidia_graph.compare, which calls interleaved",
    "nvidia_degree_rules.py": "through nvidia_graph.compare, which calls interleaved",
    "nvidia_hnsw_cuvs.py": "through nvidia_graph.compare, which calls interleaved",
    "nvidia_three_way.py": "through nvidia_graph.compare, which calls interleaved",
    "torchtpu_pallas_probe.py": "by hand, as interleaved does: run alone in a notebook, without timing.py",
    "tpu_backend_check.py": "by hand, as interleaved does: run alone in a notebook, without timing.py",
}

ALLOWED = {**SINGLE, **NOT_CONVERTED, **OTHERWISE}


def scripts():
    return sorted(p for p in BENCHMARKS.glob("*.py") if p.name != "timing.py")


def test_lists_are_disjoint_and_exist():
    assert len(ALLOWED) == len(SINGLE) + len(NOT_CONVERTED) + len(OTHERWISE)
    names = {p.name for p in scripts()}
    assert not set(ALLOWED) - names, f"listed but gone: {sorted(set(ALLOWED) - names)}"


@pytest.mark.parametrize("path", scripts(), ids=lambda p: p.name)
def test_timed_scripts_interleave(path):
    text = path.read_text(encoding="utf-8")
    times, interleaves = bool(TIMES.search(text)), bool(INTERLEAVED.search(text))
    if path.name in ALLOWED:
        assert times and not interleaves, (
            f"{path.name} is listed as not interleaving but now {'interleaves' if interleaves else 'times nothing'}: "
            "remove it from the list")
    else:
        assert interleaves or not times, (
            f"{path.name} times without timing.interleaved: time candidates together (benchmarks/timing.py), "
            "or, for a single measurement written before the rule, see this test's lists")
