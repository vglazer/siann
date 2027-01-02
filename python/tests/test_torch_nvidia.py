"""siann.Index through PyTorch's NVIDIA path (backend="torch" on CUDA): exact search on the GPU, every metric,
identical to the CPU's; fewer vectors than k; the IVF's Triton scan, finding the CPU IVF's neighbors, every
metric, and an IVF index searched through it; a graph index searched on the GPU by siann's Triton kernel,
calibrated, routed, saved and loaded. Runs where that path is active: on an NVIDIA GPU, or on PyTorch's CPU device
under Triton's interpreter (SIANN_TORCH_DEVICE=cpu TRITON_INTERPRET=1, as CI runs it)."""
import siann
from siann import _backends

import numpy as np
import pytest

torch_backend = _backends.get("torch")
pytestmark = pytest.mark.skipif(not torch_backend.available() or torch_backend.device() == "mps",
                                reason="PyTorch's NVIDIA path is not active (no CUDA, no SIANN_TORCH_DEVICE)")


@pytest.fixture(params=["triton", "cuda"])
def kernel(request):
    """Each of siann's NVIDIA graph kernels (siann._graph.nvidia_graph chooses between them): Triton's, and CUDA's
    where CuPy is installed (Kaggle's sessions), so that both are held to the CPU search the same way."""
    if request.param == "cuda":
        pytest.importorskip("cupy", reason="CuPy (NVRTC) is not installed: siann's CUDA graph kernel needs it")
        if torch_backend.device() != "cuda":
            pytest.skip("the CUDA graph kernel runs on an NVIDIA GPU only (not under Triton's interpreter)")
        from siann import cuda_graph
        return cuda_graph
    from siann import triton_graph
    return triton_graph


@pytest.mark.parametrize("metric", siann.METRICS)
def test_exact_on_the_gpu_matches_the_cpu(metric):
    rng = np.random.default_rng(5)
    xb = rng.standard_normal((5000, 24), dtype=np.float32)
    xq = rng.standard_normal((70, 24), dtype=np.float32)
    index = siann.Index(xb, metric, backend="torch")
    gpu, cpu = index.search(xq, 10, device="gpu"), index.search(xq, 10, device="cpu")
    assert np.array_equal(gpu.indices, cpu.indices)
    assert np.allclose(gpu.scores, cpu.scores, rtol=1e-5)


def test_fewer_than_k():
    rng = np.random.default_rng(6)
    res = siann.Index(rng.standard_normal((3, 8), dtype=np.float32), "l1", backend="torch").search(
        rng.standard_normal((2, 8), dtype=np.float32), 5, device="gpu")
    assert (res.indices[:, 3:] == -1).all() and sorted(res.indices[0, :3]) == [0, 1, 2]


@pytest.mark.parametrize("metric", ["l2", "ip", "l1", "linf"])
@pytest.mark.parametrize("storage", ["float32", "uint8"])
def test_ivf_scan_finds_what_the_cpu_ivf_finds(metric, storage):
    from siann._ivf import IVF
    from siann.ivf_triton import CudaIVF
    rng = np.random.default_rng(12)
    xb = rng.standard_normal((2500, 12)).astype(np.float32)
    xq = rng.standard_normal((10, 12)).astype(np.float32)
    if storage == "uint8":                          # bytes, and ties at the k-th distance
        xb = rng.integers(0, 256, (2500, 12)).astype(np.float32)
        xq = (xq * 60 + 128).astype(np.float32)
    ivf = IVF(xb, metric, 30, "uint8" if storage == "uint8" else "float", "cpu", gpu=None)
    g = CudaIVF(xb, ivf.built, metric, storage, device=torch_backend.device())
    for k, nprobe in ((10, 4), (33, 30)):
        got, want = g.search(xq, k, nprobe), ivf.search(xq, k, nprobe, "cpu-query")
        assert all(len(set(r)) == k for r in got)
        exact = siann.Index(xb, metric)
        gs = np.sort(exact._scores(xq, got), axis=1)
        ws = np.sort(exact._scores(xq, want), axis=1)
        assert np.allclose(gs, ws, rtol=1e-5)


def test_the_ivf_searches_on_the_gpu():
    rng = np.random.default_rng(7)
    xb = rng.standard_normal((4000, 16), dtype=np.float32)
    xq = rng.standard_normal((30, 16), dtype=np.float32)
    index = siann.Index(xb, "l2", backend="torch", recall=0.9, calibration_queries=xq, kind="ivf")
    assert index._ivf_path(64, "gpu") == "gpu-query"                 # siann's default routes, untuned
    assert "lists stored as float16 on the GPU" in str(index.plan)
    gpu, cpu = index.search(xq, 10, device="gpu").indices, index.search(xq, 10, device="cpu").indices
    assert np.mean([len(set(a) & set(b)) / 10 for a, b in zip(gpu, cpu, strict=True)]) >= 0.98


@pytest.mark.parametrize("k", [1, 10, 33])
def test_selection_kernel_orders_by_distance_then_column(k):
    from siann.triton_kernels import select_k

    import torch
    rng = np.random.default_rng(k)
    d = rng.integers(-3, 4, (45, 3000)).astype(np.float32)        # negative values, and ties everywhere
    d[:, :5] = -0.0                                                 # signed zeros tie with +0.0
    got = select_k(torch.from_numpy(d).to(torch_backend.device()), k).cpu().numpy()
    want = np.stack([np.lexsort((np.arange(d.shape[1]), row + 0.0))[:k] for row in d])
    assert np.array_equal(got, want)


def test_the_graph_kernel_reads_rows_padded_to_its_chunk(kernel):
    """The Triton graph kernel never sees a dimension that is not a multiple of its chunk (DCH): on Triton 3.8 it
    faulted on a T4 at GloVe's 100 dimensions and ran at 128 (2026-12-26). device_rows pads with zeros (no distance
    changes), a padded index keeps its copy padded, and a search at an odd dimension still finds the CPU's."""
    from siann import triton_graph
    from siann._cpu import graph_candidates
    from siann._graph_build import build_links

    import torch
    dev = torch_backend.device()
    for d, want in ((24, 32), (100, 128), (128, 128)):
        x = torch.zeros((5, d), device=dev)
        assert triton_graph.device_rows(x).shape == (5, want)
    x128 = torch.zeros((5, 128), device=dev)
    assert triton_graph.device_rows(x128) is x128                     # already padded: no copy
    rng = np.random.default_rng(12)
    xb = rng.standard_normal((1500, 100), dtype=np.float32)
    xq = rng.standard_normal((16, 100), dtype=np.float32)
    links, _ = build_links(xb, "l2", 32, device="cpu", gpu=None)
    found = kernel.search(torch.from_numpy(np.array(xb)).to(dev), torch.from_numpy(np.array(links)).to(dev),
                                triton_graph.entries(len(xb), 40, dev), xq, 10, 40, "l2")
    cpu = np.asarray(graph_candidates(xb, np.ascontiguousarray(links, dtype=np.int64), "l2", xq, 10, 40))[:, :10]
    assert np.mean([len(set(a) & set(b)) / 10 for a, b in zip(found, cpu, strict=True)]) >= 0.95
    from siann._graph import Graph
    g = Graph(xb, "l2", "float32", links=links, gpu="torch")          # a graph index's own device copy
    assert g._on_device()["x"].shape[1] == 128                         # padded once, as the kernel reads it


@pytest.mark.parametrize("metric", ["l2", "ip", "l1", "linf"])
def test_graph_kernel_finds_what_the_cpu_graph_search_finds(metric, kernel):
    from siann import triton_graph
    from siann._cpu import graph_candidates
    from siann._graph_build import build_links

    import torch
    rng = np.random.default_rng(11)
    xb = rng.standard_normal((1500, 12), dtype=np.float32)
    xq = rng.standard_normal((16, 12), dtype=np.float32)
    links, _ = build_links(xb, metric, 32, device="cpu", gpu=None)
    truth = siann.Index(xb, metric).search(xq, 10).indices
    dev = torch_backend.device()
    found = kernel.search(torch.from_numpy(np.array(xb)).to(dev), torch.from_numpy(np.array(links)).to(dev),
                                triton_graph.entries(len(xb), 40, dev), xq, 10, 40, metric)
    cpu = graph_candidates(xb, np.ascontiguousarray(links, dtype=np.int64), metric, xq, 10, 40)

    def recall(f):
        return np.mean([len(set(a) & set(t)) / 10 for a, t in zip(f, truth, strict=True)])
    assert all(len(set(r)) == len(r) for r in found)
    assert recall(found) >= recall(cpu) - 0.03 and recall(found) >= 0.9


def test_graph_kernel_with_fewer_vectors_than_k(kernel):
    from siann import triton_graph

    import torch
    dev = torch_backend.device()
    x = torch.from_numpy(np.arange(12, dtype=np.float32).reshape(3, 4)).to(dev)
    links = torch.full((3, 16), -1, dtype=torch.int32, device=dev)   # 16 links, as siann's smallest degree, most empty
    links[:, :2] = torch.tensor([[1, 2], [0, 2], [0, 1]], dtype=torch.int32, device=dev)
    found = kernel.search(x, links, triton_graph.entries(3, 10, dev), np.zeros((1, 4), np.float32), 5, 10, "l2")
    assert found[0].tolist() == [0, 1, 2, -1, -1]


@pytest.fixture(scope="module")
def graph_index():
    """A graph index (kind="graph") on the NVIDIA path, untuned (siann's default routes), the build's 64 nearest of
    each vector found by the CPU's scan, named (each GPU search through Triton's interpreter takes a tenth of a
    second per query; the GPU's scan is the IVF's, tested above)."""
    rng = np.random.default_rng(7)
    xb = rng.standard_normal((2000, 16), dtype=np.float32)
    xq = rng.standard_normal((24, 16), dtype=np.float32)
    index = siann.Index(xb, "l2", backend="torch", recall=0.9, kind="graph", calibration_queries=xq,
                        graph_knn_scan="cpu")
    assert "each vector's nearest by the cpu scan" in str(index.plan)        # the scan asked for is the one used
    return index, xb, xq


def test_graph_searches_on_the_gpu(graph_index):
    index, xb, xq = graph_index
    g = index._ivf.graph
    from siann import _graph
    label = ("siann's CUDA search" if _graph.nvidia_graph(g.itopk, xb.shape[1], torch_backend.device(),
                                                      g.nvidia_kernel) == "cuda"
             else "siann's Triton search")                  # CUDA on a GPU with CuPy, Triton's interpreter here
    assert g.gpu_search == "siann" and g.gpu_label == label and g.itopk is not None
    assert index._ivf_path(64, "gpu") == "gpu-graph" and index._ivf_path(1, "gpu") == "gpu-graph"
    plan = str(index.plan)
    assert f"on the GPU, {label} width" in plan
    truth = siann.Index(xb, "l2").search(xq, 10).indices
    found = index.search(xq, 10, device="gpu").indices
    assert np.mean([len(set(f) & set(t)) / 10 for f, t in zip(found, truth, strict=True)]) >= 0.85


def test_graph_saved_and_loaded_keeps_its_gpu_width(graph_index, tmp_path):
    index, _, xq = graph_index
    index.save(tmp_path / "g.npz")
    back = siann.Index.load(tmp_path / "g.npz")
    assert back._ivf.graph.gpu_search == "siann" and back._ivf.graph.itopk == index._ivf.graph.itopk
    assert "calibrated here" not in str(back.plan)
    assert np.array_equal(back.search(xq[:6], 10, device="gpu").indices, index.search(xq[:6], 10, device="gpu").indices)



READ_ONLY = """
import warnings
import numpy as np
import siann
rng = np.random.default_rng(3)
xb, xq = rng.standard_normal((2000, 16), dtype=np.float32), rng.standard_normal((24, 16), dtype=np.float32)
xb.flags.writeable = xq.flags.writeable = False
extra = {} if KIND == "exact" else {"recall": 0.9, "kind": KIND, "calibration_queries": xq}
if KIND == "graph":
    extra["graph_knn_scan"] = "cpu"                     # the CPU's scan: Triton's interpreter is slow
with warnings.catch_warnings(record=True) as seen:
    warnings.simplefilter("always")
    index = siann.Index(xb, "l2", backend="torch", **extra)
    index.search(xq, 10, device="gpu")
assert KIND != "graph" or "nearest by the cpu scan" in str(index.plan)
print(sum("not writable" in str(w.message) for w in seen))
"""


@pytest.mark.parametrize("kind", ["exact", "ivf", "graph"])
def test_read_only_vectors_and_queries_raise_no_warning(kind):
    """PyTorch warns when given a read-only array (the index's own vectors are read-only, and queries may be):
    siann only reads them, so its builds and searches raise no such warning. Each kind in a process of its own,
    as PyTorch shows the warning once a process, and a conversion that silences it uses up that once."""
    import subprocess
    import sys
    out = subprocess.run([sys.executable, "-c", f"KIND = {kind!r}" + READ_ONLY], capture_output=True, text=True,
                         encoding="utf-8", check=True)
    assert out.stdout.split()[-1] == "0", out.stdout + out.stderr
    assert "not writable" not in out.stderr


@pytest.mark.parametrize("metric", ["l2", "ip"])
def test_graph_kernel_starts_from_cuvs_s_nodes(metric, kernel):
    """From cuVS's starting nodes (more than the width, the nearest kept), the kernel finds what the CPU's search
    from them finds; entries past the width are read."""
    from siann import triton_graph

    import torch
    rng = np.random.default_rng(13)
    xb = rng.standard_normal((1500, 12), dtype=np.float32)
    xq = rng.standard_normal((16, 12), dtype=np.float32)
    index = siann.Index(xb, metric, recall=0.95, kind="graph", device="cpu", entries="cuvs", stop="none")
    g = index._ivf.graph
    dev = torch_backend.device()
    x, links = torch.from_numpy(np.array(xb)).to(dev), torch.from_numpy(np.array(g.links())).to(dev)
    e = triton_graph.cuvs_entries(len(xb), 40, g.degree, dev)
    assert len(e) > 40
    found = kernel.search(x, links, e, xq, 10, 40, metric, len(e))
    cpu = index.search(xq, 10, path="cpu-graph", ef=40).indices
    assert np.mean([set(a) == set(b) for a, b in zip(found, cpu, strict=True)]) >= 0.9
    late = torch.cat([torch.full((40,), -1, dtype=torch.int32, device=dev), e])
    assert (kernel.search(x, links, late, xq, 10, 40, metric) == -1).all()
    read = kernel.search(x, links, late, xq, 10, 40, metric, len(late))
    assert np.mean([len(set(a) & set(b)) / 10 for a, b in zip(read, found, strict=True)]) >= 0.9


RULE_CASES = [("distance", ((1.1) ** 2, None), {"gamma": 0.1}),
              ("step", (None, (16, 5, None)), {"patience": 5, "depth": 16}),
              ("pip", (None, (10, 2, None)), {"patience": 2}),
              ("decay", (None, (10, 3, (1.8, 0.5, 0.3))), {"patience": 3, "tau": 1.8, "beta": 0.5, "epsilon": 0.3})]


@pytest.mark.parametrize("metric", ["l2", "ip"])
@pytest.mark.parametrize(("name", "rules", "stop"), RULE_CASES)
def test_graph_kernel_applies_the_rules_as_the_cpu_does(metric, name, rules, stop, kernel):
    """From the same starts (cuVS's) and width, the Triton kernel under each early-termination rule finds what the
    CPU's search finds in the same number of expansions, query for query."""
    from siann import triton_graph

    import torch
    if metric == "ip" and rules[0] is not None:
        pytest.skip("the inner product has no Adaptive Beam Search")
    rng = np.random.default_rng(17)
    xb = rng.standard_normal((1500, 12), dtype=np.float32)
    xq = rng.standard_normal((16, 12), dtype=np.float32)
    index = siann.Index(xb, metric, recall=0.95, kind="graph", device="cpu", entries="cuvs", stop="none")
    g = index._ivf.graph
    dev = torch_backend.device()
    e = triton_graph.cuvs_entries(len(xb), 40, g.degree, dev)
    x, links = torch.from_numpy(np.array(xb)).to(dev), torch.from_numpy(np.array(g.links())).to(dev)
    found, work = kernel.search(x, links, e, xq, 10, 40, metric, len(e), rules=rules, work=True)
    cpu = index.graph_stats(xq, 10, ef=40, stop=stop)
    assert all(set(a) == set(b) for a, b in zip(found, cpu.indices, strict=True))
    assert np.array_equal(work[:, 0], cpu.hops)


@pytest.mark.parametrize("degree", [64, 128])
def test_graph_kernel_at_a_wide_search_finds_what_the_cpu_does(degree, kernel):
    """At a width whose kept set is 1,024 wide, the kernel finds what the CPU's search finds from the same starts, in
    the same expansions."""
    from siann import triton_graph

    import torch
    rng = np.random.default_rng(23)
    xb = rng.standard_normal((8000, 12), dtype=np.float32)
    xq = rng.standard_normal((4, 12), dtype=np.float32)
    index = siann.Index(xb, "l2", recall=0.95, kind="graph", device="cpu", entries="cuvs", stop="none",
                        graph_degree=degree)
    g = index._ivf.graph
    dev = torch_backend.device()
    if kernel.__name__.endswith("cuda_graph") and not kernel.fits(600, xb.shape[1]):
        pytest.skip("600 wide does not fit the CUDA kernel's shared memory at this dimension: Triton searches it")
    e = triton_graph.cuvs_entries(len(xb), 600, g.degree, dev)
    x, links = torch.from_numpy(np.array(xb)).to(dev), torch.from_numpy(np.array(g.links())).to(dev)
    found, work = kernel.search(x, links, e, xq, 10, 600, "l2", len(e), work=True)
    cpu = index.graph_stats(xq, 10, ef=600, stop="none")
    assert triton_graph.blocks(600) == 1024
    assert all(set(a) == set(b) for a, b in zip(found, cpu.indices, strict=True))
    assert np.array_equal(work[:, 0], cpu.hops)


def test_a_graph_index_tunes_the_gpu_s_own_rules(tmp_path):
    rng = np.random.default_rng(19)
    xb = rng.standard_normal((1000, 16), dtype=np.float32)
    xq = rng.standard_normal((90, 16), dtype=np.float32)
    index = siann.Index(xb, "l2", backend="torch", recall=0.95, kind="graph", calibration_queries=xq[:60],
                        stop="distance")
    g = index._ivf.graph
    if g.itopk is None:
        pytest.skip("the Triton search does not search this index")
    gpu = index.stop["gpu"]
    assert gpu["rule"] == "distance" and gpu["width"] == g.itopk
    found = index.search(xq[60:], 10, path="gpu-graph").indices
    index.save(tmp_path / "t.siann")
    back = siann.Index.load(tmp_path / "t.siann", backend="torch")
    assert back.stop == index.stop
    assert np.array_equal(back.search(xq[60:], 10, path="gpu-graph").indices, found)


@pytest.mark.parametrize("metric", ["l2", "l1", "linf"])
def test_an_hnsw_graph_s_layer_zero_on_the_gpu(metric):
    """An HNSW graph FAISS built (M 12: 24 links, padded to 32), by L2, L1 or L-infinity: its layer 0 searched by the
    Triton kernel from spread starting nodes (an L1 graph built by FAISS, searched on NVIDIA, where cuVS has no L1
    graph search)."""
    from pathlib import Path
    files = Path(__file__).parent / "faiss_files"
    q = np.load(files / "hnsw_search.npz")["queries"]
    index = siann.Index.from_hnsw(files / f"hnsw_{metric}.faiss", metric, 0.9, backend="torch",
                                  calibration_queries=q[:100], stop="none")
    assert "gpu-graph" in index.paths and index._ivf.graph.gpu_links().shape[1] == 32
    truth = index.search(q[100:150], 10, path="cpu-exact").indices
    found = index.search(q[100:150], 10, path="gpu-graph").indices
    assert np.mean([len(set(a) & set(t)) / 10 for a, t in zip(found, truth, strict=True)]) >= 0.85
