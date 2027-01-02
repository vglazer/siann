"""siann's CUDA graph kernel (siann.cuda_graph) without a GPU: which NVIDIA kernel siann._graph.nvidia_graph picks, and
the source the kernel compiles. Its search itself is held to the CPU search on an NVIDIA GPU (test_torch_nvidia.py's
graph-kernel tests, run for both kernels)."""
from siann import _graph, cuda_graph, graph_metal

import pytest


def test_the_choice_can_be_forced(monkeypatch):
    for forced in ("cuda", "triton"):
        monkeypatch.setenv("SIANN_NVIDIA_GRAPH", forced)
        assert _graph.nvidia_graph(64, 100, "cuda") == forced
        assert _graph.nvidia_graph(64, 100, "cpu") == forced


def test_triton_off_a_cuda_device_or_without_cupy(monkeypatch):
    monkeypatch.delenv("SIANN_NVIDIA_GRAPH", raising=False)
    assert _graph.nvidia_graph(64, 100, "cpu") == "triton"            # Triton's interpreter on PyTorch's CPU device
    monkeypatch.setattr(_graph, "_cupy", lambda: False)
    assert _graph.nvidia_graph(64, 100, "cuda") == "triton"


def test_triton_by_default_cuda_only_where_tuning_kept_it_and_the_width_fits(monkeypatch):
    """Triton is the default even with CuPy on a CUDA device (the CUDA kernel is slower on some graphs: T4, 2027-01-01);
    the CUDA search only where index.tune() kept it, and only at a width that fits its shared memory."""
    monkeypatch.delenv("SIANN_NVIDIA_GRAPH", raising=False)
    monkeypatch.setattr(_graph, "_cupy", lambda: True)
    assert _graph.nvidia_graph(64, 100, "cuda") == "triton"
    assert _graph.nvidia_graph(64, 100, "cuda", tuned="cuda") == "cuda"
    wide = next(w for w in (2048, 4096, 8192, 16384) if graph_metal.wide(w, 960))
    assert not cuda_graph.fits(wide, 960)
    assert _graph.nvidia_graph(wide, 960, "cuda", tuned="cuda") == "triton"
    monkeypatch.setattr(_graph, "_cupy", lambda: False)
    assert _graph.nvidia_graph(64, 100, "cuda", tuned="cuda") == "triton"


def test_the_source_reads_rows_by_their_stride():
    """The NVIDIA rows are padded for the Triton kernel (triton_graph.device_rows): the CUDA kernel reads D
    coordinates of each row at a stride of XS."""
    src = cuda_graph.source("l2", "float16", 100, 10, 128, 512, 64, 128)
    assert "#define D 100u" in src and "#define XS 128u" in src
    assert src.count("x + (size_t)c * XS") == 2 and "x + (size_t)c * D" not in src
    assert "#define XS 100u" in cuda_graph.source("l2", "float32", 100, 10, 128, 512, 64)   # unpadded by default


@pytest.mark.parametrize("metric", ["l1", "l2", "linf", "ip"])
@pytest.mark.parametrize("x_type", ["float32", "float16", "uint8"])
def test_every_metric_and_row_type_has_source(metric, x_type):
    src = cuda_graph.source(metric, x_type, 32, 10, 64, 256, 64)
    assert "extern \"C\" __global__ void graph_beam" in src and "combine(" in src and "typedef" in src


def test_rows_narrower_than_the_queries_are_refused():
    np = pytest.importorskip("numpy")
    torch = pytest.importorskip("torch")
    x = torch.zeros((8, 4), dtype=torch.float32)
    links = torch.zeros((8, 64), dtype=torch.int32)
    with pytest.raises(ValueError, match="the rows have 4 coordinates, the queries 8"):
        cuda_graph.search(x, links, torch.zeros(16, dtype=torch.int32), np.zeros((1, 8), np.float32), 1, 16, "l2")


def test_the_plan_names_the_cuda_search_where_cupy_is(monkeypatch):
    """The label names the kernel that searches: CUDA only on a CUDA device with CuPy, at a width that fits."""
    from siann import _backends

    import numpy as np

    class G:
        gpu, itopk, x, nvidia_kernel = "torch", 64, np.zeros((1, 100), np.float32), "cuda"
    monkeypatch.delenv("SIANN_NVIDIA_GRAPH", raising=False)
    monkeypatch.setattr(_graph, "triton_search", lambda gpu: True)
    monkeypatch.setattr(_backends.get("torch"), "device", lambda: "cuda")
    monkeypatch.setattr(_graph, "_cupy", lambda: True)
    assert _graph.Graph.gpu_label.fget(G()) == "siann's CUDA search"
    untuned = G()
    untuned.nvidia_kernel = None
    assert _graph.Graph.gpu_label.fget(untuned) == "siann's Triton search"
    monkeypatch.setattr(_graph, "_cupy", lambda: False)
    assert _graph.Graph.gpu_label.fget(G()) == "siann's Triton search"
    monkeypatch.setattr(_graph, "_cupy", lambda: True)
    monkeypatch.setattr(_backends.get("torch"), "device", lambda: "cpu")   # Triton's interpreter, CuPy or not
    assert _graph.Graph.gpu_label.fget(G()) == "siann's Triton search"


def test_the_plan_says_which_search_runs_and_how_the_cuda_search_is_chosen(monkeypatch):
    monkeypatch.setattr(_graph, "_cupy", lambda: False)
    line = _graph.nvidia_plan_line()
    assert "Triton search" in line and "siann[cuda12]" in line and "index.tune()" in line
    monkeypatch.setattr(_graph, "_cupy", lambda: True)
    line = _graph.nvidia_plan_line()
    assert "Triton search" in line and "index.tune()" in line and "pip install" not in line
    assert "siann's CUDA search" in _graph.nvidia_plan_line("cuda")


def test_the_extras_name_cupy_for_each_cuda_version():
    import tomllib
    from pathlib import Path
    project = tomllib.loads((Path(__file__).resolve().parents[2] / "pyproject.toml").read_text(encoding="utf-8"))
    extras = project["project"]["optional-dependencies"]
    assert [d.split(">=")[0] for d in extras["cuda12"]] == ["cupy-cuda12x"]
    assert [d.split(">=")[0] for d in extras["cuda13"]] == ["cupy-cuda13x"]


def test_a_saved_index_keeps_the_kernel_tuning_kept(tmp_path):
    """index.tune()'s choice of NVIDIA's graph kernel is saved with the index, as its other tuned choices are; an index
    saved before the choice existed loads untuned (Triton)."""
    import siann

    import numpy as np
    rng = np.random.default_rng(5)
    xb = rng.standard_normal((2000, 16), dtype=np.float32)
    index = siann.Index(xb, "l2", recall=0.9, kind="graph", device="cpu", graph_knn_scan="cpu",
                        calibration_queries=rng.standard_normal((50, 16), dtype=np.float32))
    assert index._ivf.graph.nvidia_kernel is None
    index._ivf.graph.nvidia_kernel = "cuda"
    index.save(tmp_path / "tuned.siann")
    assert siann.Index.load(tmp_path / "tuned.siann")._ivf.graph.nvidia_kernel == "cuda"
