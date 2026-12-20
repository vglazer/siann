"""HNSW graphs FAISS built, imported by Index.from_hnsw: siann's search of them (HNSW's greedy descent of the upper
layers, then siann's best-first search on layer 0) finds exactly what FAISS's own search finds at the same width,
computing one distance more per query (the entry point's, which FAISS's statistics leave out); the import from
an index or a file, calibration and the early-termination rules as for any graph, saving, loading and serving
from Rust (the crate loads the layers and the rules), growth, and the errors.

FAISS builds and searches in a separate process (BUILD): its OpenMP runtime and PyTorch's cannot both start in
one process on macOS, and other tests start PyTorch's. Reading an index, all siann does, starts neither."""
import json
import subprocess
import sys

import siann
import siann._graph
from siann._cpu import Core

import numpy as np
import pytest

faiss = pytest.importorskip("faiss")

EFS = (10, 24, 80)

# Builds each index the tests read (and FAISS's own searches of the first two) in a process of its own.
BUILD = """
import json, sys
import numpy as np, faiss
out = sys.argv[1]
spec = json.loads(sys.argv[2])
for name, s in spec.items():
    rng = np.random.default_rng(s["seed"])
    x = rng.standard_normal((s["n"], 24), dtype=np.float32)
    q = rng.standard_normal((400, 24), dtype=np.float32)
    metric = faiss.METRIC_INNER_PRODUCT if s["metric"] == "ip" else faiss.METRIC_L2
    if s["kind"] == "flat":
        f = faiss.IndexFlatL2(24)
    elif s["kind"] == "sq":
        f = faiss.IndexHNSWSQ(24, faiss.ScalarQuantizer.QT_8bit, 8)
        f.train(x)
    else:
        f = faiss.IndexHNSWFlat(24, 12, metric)
        f.hnsw.efConstruction = 64
    f.add(x[:s.get("built", s["n"])])
    faiss.write_index(f, f"{out}/{name}.faiss")
    if s.get("search"):
        found = {}
        for ef in s["search"]:
            f.hnsw.efSearch = ef
            faiss.cvar.hnsw_stats.reset()
            _, ids = f.search(q, 10)
            found[f"ids{ef}"] = ids
            found[f"ndis{ef}"] = np.array(faiss.cvar.hnsw_stats.ndis)
        np.savez(f"{out}/{name}.npz", **found)
"""

SPEC = {"l2": {"seed": 1, "n": 6000, "metric": "l2", "kind": "hnsw", "search": EFS},
        "ip": {"seed": 1, "n": 6000, "metric": "ip", "kind": "hnsw", "search": EFS},
        "file": {"seed": 2, "n": 6000, "metric": "l2", "kind": "hnsw"},
        "served": {"seed": 3, "n": 6000, "metric": "l2", "kind": "hnsw"},
        "grown": {"seed": 5, "n": 6000, "built": 5000, "metric": "l2", "kind": "hnsw"},
        "small_ip": {"seed": 6, "n": 500, "metric": "ip", "kind": "hnsw"},
        "flat": {"seed": 6, "n": 500, "metric": "l2", "kind": "flat"},
        "sq": {"seed": 6, "n": 500, "metric": "l2", "kind": "sq"}}


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    out = tmp_path_factory.mktemp("hnsw")
    subprocess.run([sys.executable, "-c", BUILD, str(out), json.dumps(SPEC)], check=True)
    return out


def data(seed: int, n: int = 6000, d: int = 24):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n, d), dtype=np.float32), rng.standard_normal((400, d), dtype=np.float32)


def graph_line(index: siann.Index) -> str:
    return next(line.strip() for line in str(index.plan).splitlines() if "graph index" in line)


def recall(found: np.ndarray, truth: np.ndarray) -> float:
    return float(np.mean([len(set(a) & set(t)) / 10 for a, t in zip(found, truth, strict=True)]))


@pytest.mark.parametrize("metric", ["l2", "ip"])
def test_siann_finds_what_faiss_finds_at_the_same_width(metric, built):
    _, q = data(1)
    f = faiss.read_index(str(built / f"{metric}.faiss"))                # an index, not a file, given
    index = siann.Index.from_hnsw(f, metric, 0.9, calibration_queries=q[:200], stop="none")
    g = index._ivf.graph
    assert g.layers is not None and g.links().shape[1] == 2 * 12 and not g.on_gpu
    core = index._ivf.core("graph")
    faiss_found = np.load(built / f"{metric}.npz")
    for ef in EFS:
        assert np.array_equal(g.search_cpu(q, 10, ef), faiss_found[f"ids{ef}"])
        distances = core.graph_stats(q, 10, ef)[3]
        assert distances.sum() == int(faiss_found[f"ndis{ef}"]) + len(q)


def test_from_a_file_calibrated_and_planned(built):
    _, q = data(2)
    index = siann.Index.from_hnsw(built / "file.faiss", "l2", 0.95, calibration_queries=q[:200], stop="none",
                                  tune=True)
    assert index.kind == "graph" and index.stop["rule"] == "none" and index._tune
    assert "routing measured" in str(index.plan)
    line = graph_line(index)
    assert line.startswith("graph index: HNSW (24 links per vector on layer 0, searched by siann), imported from "
                           "file.faiss (FAISS ")
    assert "from where HNSW's greedy descent of its" in line and "the GPU does not search it" in line
    truth = index.search(q[200:], 10, path="cpu-exact").indices
    assert recall(index.search(q[200:], 10, path="cpu-graph").indices, truth) >= 0.95 - 0.03


def test_saved_loaded_and_served_from_rust_with_its_layers_and_rule(built, tmp_path):
    _, q = data(3)
    index = siann.Index.from_hnsw(built / "served.faiss", "l2", 0.95, calibration_queries=q[:200], stop="pip")
    g = index._ivf.graph
    assert g.patience is not None
    found = index.search(q, 10, path="cpu-graph").indices
    path = tmp_path / "i.siann"
    index.save(path)
    loaded = siann.Index.load(path)
    lg = loaded._ivf.graph
    assert lg.layers["entry"] == g.layers["entry"] and lg.layers["widths"] == g.layers["widths"]
    assert np.array_equal(lg.layers["levels"], g.layers["levels"])
    assert np.array_equal(lg.layers["links"], g.layers["links"])
    assert graph_line(loaded) == graph_line(index)
    assert np.array_equal(loaded.search(q, 10, path="cpu-graph").indices, found)
    want = index._ivf.core("graph").graph_stats(q, 10, g.ef)
    got = Core.load(path).graph_stats(np.ascontiguousarray(q), 10, g.ef)
    assert np.array_equal(got[0], want[0]) and np.array_equal(got[3], want[3])     # layers and patience alike


def test_the_crate_loads_the_stopping_rules_of_any_graph(tmp_path):
    """Not HNSW's alone: a CAGRA graph's rules, saved, are the rules the crate searches with."""
    x, q = data(4, n=4000)
    index = siann.Index(x, "l2", recall=0.95, kind="graph", graph_builder="siann", calibration_queries=q[:200],
                        stop={"gamma": 0.1, "patience": 20})
    index.save(tmp_path / "c.siann")
    g = index._ivf.graph
    want = index._ivf.core("graph").graph_stats(q, 10, g.ef)
    got = Core.load(tmp_path / "c.siann").graph_stats(np.ascontiguousarray(q), 10, g.ef)
    assert np.array_equal(got[0], want[0]) and np.array_equal(got[3], want[3])


def test_added_vectors_join_layer_zero(built):
    x, q = data(5)
    index = siann.Index.from_hnsw(built / "grown.faiss", "l2", 0.9, calibration_queries=q[:200], stop="none")
    index.add(x[5000:])
    if index._buf is not None:
        index._merge("test")
    g = index._ivf.graph
    assert g.layers is not None and len(g.layers["levels"]) == len(x) and not g.on_gpu
    assert (g.layers["levels"][5000:] == 0).all()
    truth = index.search(q[200:], 10, path="cpu-exact").indices
    assert recall(index.search(q[200:], 10, path="cpu-graph").indices, truth) >= 0.85


def test_the_errors(built):
    with pytest.raises(TypeError, match="not a FAISS HNSW index"):
        siann.Index.from_hnsw(built / "flat.faiss", "l2", 0.9)
    with pytest.raises(ValueError, match="it serves 'ip' or 'cosine', not 'l2'"):
        siann.Index.from_hnsw(built / "small_ip.faiss", "l2", 0.9)
    with pytest.raises(TypeError, match="stores its vectors as"):
        siann.Index.from_hnsw(built / "sq.faiss", "l2", 0.9)
    with pytest.raises(ValueError, match="metric must be one of"):
        siann.Index.from_hnsw(built / "file.faiss", "hamming", 0.9)
