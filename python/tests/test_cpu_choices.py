"""The CPU's choices index.tune() measures (siann._cpu_choices): a split single query's threads and pieces and the
batch size exact search goes through the BLAS from, per index, kept where they were measured; and siann's threads
(siann._threads)."""
import siann
from siann import _cpu, _cpu_choices, _index, _threads

import numpy as np
import pytest

blas = pytest.mark.skipif(not _cpu.blas_available(), reason="no BLAS linked")


def data(n=20_000, d=16, seed=0):
    rng = np.random.default_rng(seed)
    centers = rng.standard_normal((50, d), dtype=np.float32)
    return centers[rng.integers(0, 50, n)] + 0.3 * rng.standard_normal((n, d), dtype=np.float32)


def test_defaults_come_from_the_engine():
    threads, pieces, blas_from = _cpu.cpu_defaults()
    assert threads >= 1 and pieces >= threads and blas_from >= 1
    index = siann.Index(data(), "l2", recall=0.9, kind="ivf", device="cpu")
    index.search(data(50, seed=1), 10, path="cpu-split", device="cpu")
    assert index._core().cpu_choices() == ((threads, pieces), blas_from)


def test_split_candidates_start_from_the_default_and_stay_within_siann_s_threads():
    cands = _cpu_choices.split_candidates((4, 16))
    assert cands[0] == (4, 16) and len(cands) == len(set(cands))
    assert all(t <= max(4, _cpu.cpu_threads()) for t, _ in cands[1:])


def test_choices_never_change_results():
    """The split's pieces and the BLAS's batch size choose how, not what: the same neighbors, ties included."""
    x, q = data(), data(200, seed=1)
    index = siann.Index(x, "l2", recall=0.9, kind="ivf", device="cpu")
    core = index._ivf.core("ivf")
    want = core.rows(q, 10, "cpu-split", index.nprobe, "auto")
    for split in ((1, 1), (2, 8), (8, 3)):
        core.set_cpu_choices(split=split)
        assert (core.rows(q, 10, "cpu-split", index.nprobe, "auto") == want).all()
    exact = core.rows(q[:24], 10, "cpu-exact")
    for cut in (1, 12, _cpu_choices.NEVER):
        core.set_cpu_choices(blas_from=cut)
        assert (core.rows(q[:24], 10, "cpu-exact") == exact).all()


@blas
def test_tune_measures_them_on_an_ivf_index_and_keeps_its_results():
    x, q = data(), data(300, seed=1)
    index = siann.Index(x, "l2", recall=0.9, kind="ivf", device="cpu")
    before = index.search(q, 10).indices
    assert index._cpu_choices == {}
    index.tune(q)
    choices = index._cpu_choices
    assert set(choices) == {"split", "blas_from"}
    assert tuple(choices["split"]) in _cpu_choices.split_candidates(_cpu.cpu_defaults()[:2])
    assert index._core().cpu_choices() == (tuple(choices["split"]), choices["blas_from"])
    assert "the CPU measured" in str(index.plan) and "pieces" in str(index.plan)
    assert (index.search(q, 10).indices == before).all()


@blas
def test_tune_measures_an_exact_index_s_blas_batch_size():
    x, q = data(), data(300, seed=1)
    index = siann.Index(x, "l2", device="cpu")
    before = index.search(q, 10).indices
    index.tune(q)
    assert set(index._cpu_choices) == {"blas_from"}
    assert "exact search through the BLAS" in str(index.plan)
    assert (index.search(q, 10).indices == before).all()


def test_metrics_without_the_blas_measure_no_batch_size():
    index = siann.Index(data(), "l1", device="cpu")
    index.tune()
    assert index._cpu_choices == {}


@blas
def test_kept_on_the_same_machine_and_left_on_another(tmp_path, monkeypatch):
    x, q = data(), data(300, seed=1)
    index = siann.Index(x, "l2", recall=0.9, kind="ivf", device="cpu", tune=True)
    choices = dict(index._cpu_choices)
    assert set(choices) == {"split", "blas_from"}
    path = str(tmp_path / "index.siann")
    index.save(path)
    same = siann.Index.load(path)
    assert same._cpu_choices == choices
    same.search(q[:1], 10, path="cpu-split", device="cpu")          # the core's IVF, added at its first search
    assert same._core().cpu_choices() == (tuple(choices["split"]), choices["blas_from"])
    monkeypatch.setattr(_index, "_machine", lambda: "Another processor (arm64, Darwin)")
    other = siann.Index.load(path)
    assert other._cpu_choices == {}
    threads, pieces, blas_from = _cpu.cpu_defaults()
    other.search(q[:1], 10, path="cpu-split", device="cpu")
    assert other._core().cpu_choices() == ((threads, pieces), blas_from)


def test_threads_left_to_rayon_where_asked(monkeypatch):
    monkeypatch.setenv("RAYON_NUM_THREADS", "3")
    assert _threads.configure() is None
    monkeypatch.delenv("RAYON_NUM_THREADS")
    monkeypatch.setattr(_threads, "performance_cores", lambda: None)
    assert _threads.configure() is None


def test_threads_are_the_performance_cores_on_a_mac_with_two_kinds():
    cores = _threads.performance_cores()
    if cores is None:
        assert _threads.THREADS is None
    else:
        assert cores >= 1
        assert _threads.THREADS in (None, cores)          # None where RAYON_NUM_THREADS was set
        if _threads.THREADS:
            assert _cpu.cpu_threads() == cores


@blas
def test_the_rust_crate_takes_the_saved_choices(tmp_path):
    """A Rust service loading the file searches with the choices tune() measured, as it takes the saved routes."""
    from siann._cpu import Core
    index = siann.Index(data(), "l2", recall=0.9, kind="ivf", device="cpu")
    index.tune(data(300, seed=1))
    path = str(tmp_path / "index.siann")
    index.save(path)
    split, blas_from = index._cpu_choices["split"], index._cpu_choices["blas_from"]
    assert Core.load(path).cpu_choices() == (tuple(split), blas_from)
