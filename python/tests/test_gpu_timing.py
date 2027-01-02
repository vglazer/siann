"""benchmarks/gpu_timing.py, the one GPU timing script: its memory plan (which builds share a process), its
matched-recall summary, and the kernel it forces, without a GPU; and the whole script through Triton's interpreter where
PyTorch's NVIDIA path is active (the Linux container, CI), so that a Kaggle session does not find its bugs."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

BENCHMARKS = Path(__file__).resolve().parents[2] / "benchmarks"
sys.path.insert(0, str(BENCHMARKS))

import gpu_timing as gt

GIB = 2 ** 30
T4 = int(14.56 * GIB)


def test_the_memory_plan_splits_the_builds_that_do_not_fit():
    """DBpedia's two builds ran out of a T4's memory on 2027-01-01: each needs a process of its own; GloVe's share one."""
    assert gt.builds_per_process(990_000, 1536, T4) == 1
    assert gt.builds_per_process(998_000, 960, T4) == 1            # GIST: 7.6 GiB a build
    assert gt.builds_per_process(1_183_514, 100, T4) == 2
    assert gt.builds_per_process(289_761, 256, T4) == 2
    assert gt.memory_per_build(1000, 10, cuvs=False) * 2 == gt.memory_per_build(1000, 10, cuvs=True)


def test_cuvs_s_single_cta_search_is_left_out_past_its_limit():
    """cuVS 26.06's single-CTA search refuses a list longer than 512 (NYTimes on a T4, 2027-01-01)."""
    assert gt.cuvs_algos(512) == ("single_cta", "multi_cta")
    assert gt.cuvs_algos(544) == ("multi_cta",)


def test_a_rerun_of_some_datasets_builds_and_times_only_those():
    import make_notebook_nvidia_cuda as m
    cells = ["".join(c["source"]) for c in m.steps("4.3.1.dev99", "0" * 40, ["nytimes", "music100"]).cells()
             if c["cell_type"] == "code"]
    steps = [c for c in cells if c.startswith("# Step")]
    timed = [c for c in steps if ": the rules, CUDA against Triton, against cuVS" in c.splitlines()[0]]
    assert len(timed) == 2 and "--dataset nytimes" in timed[0] and "--dataset music100 " in timed[1]
    built = [c for c in steps if "cuVS's graph" in c.splitlines()[0] or "build 2" in c.splitlines()[0]]
    assert built and not any("cuvs_graphs.py dbpedia" in c or "cuvs_graphs.py gist" in c for c in built)


def test_the_kernel_is_forced_inside_and_restored_after(monkeypatch):
    monkeypatch.setenv("SIANN_NVIDIA_GRAPH", "triton")
    with gt.Forced("cuda"):
        assert os.environ["SIANN_NVIDIA_GRAPH"] == "cuda"
    assert os.environ["SIANN_NVIDIA_GRAPH"] == "triton"
    monkeypatch.delenv("SIANN_NVIDIA_GRAPH")
    with gt.Forced("metal"):                                      # not an NVIDIA kernel: nothing set
        assert "SIANN_NVIDIA_GRAPH" not in os.environ
    assert "SIANN_NVIDIA_GRAPH" not in os.environ


def test_matched_recall_reads_cuvs_and_the_width_alone_at_each_candidate_s_recall():
    cand = {"cuda alone 100": {"kernel": "cuda", "recall": 0.94}, "cuda alone 130": {"kernel": "cuda", "recall": 0.95},
            "cuda alone 170": {"kernel": "cuda", "recall": 0.96}, "cuda rule": {"kernel": "cuda", "recall": 0.95},
            "cuvs single_cta 96": {"kernel": "cuvs single_cta", "recall": 0.94},
            "cuvs single_cta 128": {"kernel": "cuvs single_cta", "recall": 0.96},
            "cuvs multi_cta 96": {"kernel": "cuvs multi_cta", "recall": 0.94},
            "cuvs multi_cta 128": {"kernel": "cuvs multi_cta", "recall": 0.96}}
    qps = {"cuda alone 100": 1200, "cuda alone 130": 1000, "cuda alone 170": 800, "cuda rule": 1300,
           "cuvs single_cta 96": 1100, "cuvs single_cta 128": 900, "cuvs multi_cta 96": 600, "cuvs multi_cta 128": 500}
    build = {"candidates": cand, "calibration": {"width_alone": 130},
             "timing": {"100": {k: {"median": v} for k, v in qps.items()} | {"cuda alone 170": {"skipped": "x"}}}}
    m = gt.matched(build)["100"]
    assert m["cuda alone 130"]["cuvs_qps_at_recall"] == pytest.approx(1000)     # single-CTA, the faster, at 0.95
    assert m["cuda alone 130"]["against_cuvs"] == pytest.approx(1.0)
    assert m["cuda rule"]["against_alone"] == pytest.approx(1.3)
    assert m["cuda rule"]["against_alone_at_recall"] == pytest.approx(1.3)      # the curve read at 0.95
    assert "cuda alone 170" not in m                                             # skipped: no speed


@pytest.mark.skipif(os.environ.get("TRITON_INTERPRET") != "1" or os.environ.get("SIANN_TORCH_DEVICE") != "cpu",
                    reason="the NVIDIA branch through Triton's interpreter: the Linux container (container_tests.sh)")
def test_the_whole_script_runs_through_triton_s_interpreter(tmp_path):
    out = tmp_path / "dry.json"
    r = subprocess.run([sys.executable, "-u", str(BENCHMARKS / "gpu_timing.py"), "--synthetic", "1500", "16",
                        "--rounds", "2", "--seconds", "0.05", "--batches", "1", "10", "--out", str(out)],
                       cwd=BENCHMARKS, capture_output=True, text=True, encoding="utf-8", timeout=900, check=False)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    res = json.loads(out.read_text(encoding="utf-8"))
    build = res["builds"][0]
    assert res["kernels"] == ["triton"] and set(build["timing"]) == {"1", "10"}
    assert all(c["searched_by"] == "siann's Triton search" for c in build["candidates"].values())
    assert all(len(c["recall_per_query"]) == res["held_out"] for c in build["candidates"].values())
