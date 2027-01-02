"""benchmarks/cuda_probe.py, the probes of siann's NVIDIA graph kernels, without a GPU: its rebuilt kernels are the
shipped kernel's source with only the probes' changes (so what they measure is the shipped kernel's work), its phase
summary's arithmetic, and the notebook steps that run it. That the rebuilt kernels compile and find what the shipped one
finds is checked on the GPU, by the probe itself (``rebuilt_matches_shipped``)."""
import sys
from pathlib import Path

import numpy as np
import pytest

BENCHMARKS = Path(__file__).resolve().parents[2] / "benchmarks"
sys.path.insert(0, str(BENCHMARKS))

from siann import cuda_graph

import cuda_probe as cp

ARGS = ("l2", "float32", 100, 10, 512, 2048, 64, 128)       # metric, rows, d, k, wmax, table, degree, stride


def _strip(src: str) -> str:
    """The probe's additions that do not change the computation taken out: its counters' argument and its reduction."""
    return "\n".join(line for line in src.replace(", long long *prof) {", ") {").splitlines()
                     if not line.startswith("#define REDUCE_OP"))


def test_without_probes_the_rebuilt_kernel_is_the_shipped_one():
    for metric in ("l2", "ip", "l1", "linf"):
        for rows in ("float32", "float16", "uint8"):
            args = (metric, rows, *ARGS[2:])
            assert _strip(cp.probe_source(*args)) == _strip(cuda_graph.source(*args[:7], xs=args[7]))


def test_clocks_add_counters_around_each_phase_and_write_five_a_query():
    src = cp.probe_source(*ARGS, clocks=True)
    for counter in ("p_tab", "p_dist", "p_merge"):
        assert src.count(f"{counter} += clock64() - p_t;") == 2        # the starting nodes' merge and each expansion's
    assert src.count("p_sel += clock64() - p_s;") == 1
    assert all(f"prof[l * 5{'' if i == 0 else f' + {i}'}]" in src for i in range(5))
    assert _strip(cp.probe_source(*ARGS)).count("clock64") == 0


def test_the_cooperative_kernel_changes_only_the_distance_loop():
    plain, coop = cp.probe_source(*ARGS), cp.probe_source(*ARGS, cooperative=True)
    assert cuda_graph._DIST in plain and cuda_graph._DIST not in coop
    assert coop.count("__ballot_sync(FULL, c >= 0)") == 2
    assert coop.replace(cp._COOP_DIST, cuda_graph._DIST) == plain
    assert "fmaxf((a), (b))" in cp.probe_source("linf", *ARGS[1:], cooperative=True)


def test_a_template_that_changed_is_refused():
    with pytest.raises(ValueError, match="expected one"):
        cp._once("abc abc", "abc", "x")


def test_the_phase_summary_gives_shares_and_cycles_a_distance():
    prof = np.array([[10, 20, 50, 10, 100], [30, 20, 70, 30, 200]])
    work = np.array([[2, 10], [4, 30]])
    s = cp.phase_summary(prof, work)
    assert s["total"] == 150 and s["distance"] == 60
    assert s["shares"]["distance"] == pytest.approx(0.4) and s["shares"]["other"] == pytest.approx(0.2)
    assert s["distance_cycles_per_distance"] == pytest.approx(3.0) and s["merge_cycles_per_expansion"] == pytest.approx(
        20 / 3)


def test_the_notebook_probes_each_dataset_s_first_build_and_sweeps_the_dimensions():
    import make_notebook_nvidia_cuda as m

    def steps(probe):
        return [c for c in ("".join(c["source"]) for c in m.steps("4.3.1.dev99", "0" * 40, None, probe).cells()
                            if c["cell_type"] == "code") if c.startswith("# Step") and "python -u " in c]
    plain, probed = steps(False), steps(True)                          # the steps that run scripts
    assert not any("cuda_probe.py --sweep" in c or "--probe " in c for c in plain)
    probes = [c for c in probed if "--probe " in c]
    assert len(probes) == len(m.TIMED)                                  # one a dataset, on its first build's process
    assert all("-build2.json" not in c for c in probes)
    assert sum("cuda_probe.py --sweep" in c for c in probed) == 1
