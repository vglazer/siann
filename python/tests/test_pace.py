"""siann._pace: GPU calls sized by time. A kind's first call is small; later calls take as many items as fit in
TARGET seconds at the fastest rate seen; the results are the calls' in order, whatever the split."""
import time

from siann import _pace

import pytest


def test_first_call_is_small_then_sized_by_the_rate():
    kind = ("test", "sized")
    assert _pace.items(kind, per_item=10.0, most=1000) == _pace.FIRST
    _pace.record(kind, work=1000.0, seconds=1.0)              # 1,000 units per second
    assert _pace.items(kind, per_item=10.0, most=1000) == int(_pace.TARGET * 1000 / 10)
    assert _pace.items(kind, per_item=10.0, most=7) == 7      # never above the memory's limit
    assert _pace.items(kind, per_item=1e9, most=1000) == 1    # at least one


def test_the_fastest_rate_is_kept():
    kind = ("test", "fastest")
    _pace.record(kind, work=100.0, seconds=1.0)
    _pace.record(kind, work=100.0, seconds=10.0)              # a slow call understates the rate
    assert _pace.items(kind, per_item=1.0, most=10**9) == int(_pace.TARGET * 100)


def test_paced_covers_every_item_in_order(monkeypatch):
    monkeypatch.setattr(_pace, "TARGET", 0.01)
    kind = ("test", "paced")
    calls = []

    def call(a, b):
        calls.append((a, b))
        time.sleep(0.002 * (b - a))                           # 2 ms per item: about 5 per call
        return list(range(a, b))
    out = _pace.paced(kind, 40, per_item=1.0, most=1000, call=call)
    assert [i for part in out for i in part] == list(range(40))
    assert calls[0] == (0, _pace.FIRST)
    assert all(b - a <= 10 for a, b in calls[1:])            # sized near 0.01 s, not the 1,000 allowed


def test_a_search_s_width_is_part_of_its_kind(monkeypatch):
    """Rates are kept per power-of-two band of a search's width (paced's width=): its work per unit of width grows
    with the width, so a rate measured at small widths would size calls at large ones too large."""
    assert [_pace.band(w) for w in (1, 2, 3, 64, 65, 1000, 1024)] == [1, 2, 4, 64, 128, 1024, 1024]
    monkeypatch.setattr(_pace, "TARGET", 0.01)
    kind, sizes = ("test", "banded"), []
    _pace.paced(kind, 100, 1.0, 100, lambda a, b: sizes.append(b - a) or [a], width=40)
    assert ("test", "banded", 64) in _pace._rates and kind not in _pace._rates
    sizes.clear()
    _pace.paced(kind, 100, 1.0, 100, lambda a, b: sizes.append(b - a) or [a], width=1000)
    assert sizes[0] == _pace.FIRST                     # another band: its first call small


def test_a_graph_search_at_a_new_width_starts_small(monkeypatch):
    """On the GPU: a graph search at a width band not searched before is sized by its own first, small call, however
    large the calls at another width were."""
    import siann

    import numpy as np
    import pytest
    if not siann.gpu_available():
        pytest.skip("no GPU")
    rng = np.random.default_rng(0)
    x = rng.standard_normal((5_000, 16), dtype=np.float32)
    index = siann.Index(x, "l2", recall=0.9, kind="graph", calibration_queries=x[:200] + 0.01)
    g = index._ivf.graph
    if not g.on_gpu:
        pytest.skip("the graph is not searched on the GPU here")
    sizes = []
    real = _pace.paced

    def spy(kind, n_items, per_item, most, call, width=None):
        return real(kind, n_items, per_item, most, lambda a, b: (sizes.append((width, b - a)), call(a, b))[1],
                    width=width)
    monkeypatch.setattr(_pace, "paced", spy)
    q = rng.standard_normal((2_000, 16), dtype=np.float32)
    g._search_siann(q, 10, 32)
    g._search_siann(q, 10, 32)                       # sized by the rate at width 32: large calls
    first_wide = len(sizes)
    g._search_siann(q, 10, 1000)
    assert sizes[first_wide] == (1000, _pace.FIRST)   # width 1,000: its own band, its first call small


MACOS_TIMEOUT = ("[METAL] Command buffer execution failed: Caused GPU Timeout Error "
                 "(00000002:kIOGPUCommandBufferCallbackErrorTimeout)")


def simulated_gpu(monkeypatch, too_long: int, per_item_s: float = 0.001):
    """Calls taking ``per_item_s`` per item; macOS (simulated) stops one over ``too_long`` items, and, as MLX on
    GitHub's macOS runner, the error is raised by the next synchronization (``settle``), not by the call."""
    calls, pending = [], []

    def call(a, b):
        calls.append((a, b))
        time.sleep((b - a) * per_item_s)
        if b - a > too_long:
            pending.append(MACOS_TIMEOUT)
        return list(range(a, b))

    def settle():
        if pending:
            raise RuntimeError(pending.pop())

    monkeypatch.setattr(_pace, "settle", settle)
    monkeypatch.setattr(_pace, "SETTLE_FROM", 0.0)
    return calls, call


def test_a_call_that_times_out_is_computed_again_in_calls_sized_by_its_own_rate(monkeypatch):
    """Every item covered once, in order; the retry's calls fit TARGET at the timed-out call's rate (20 items
    here), and so does every later call of the kind."""
    monkeypatch.setattr(_pace, "TARGET", 0.02)
    kind = ("test", "timeout")
    _pace.record(kind, work=1e9, seconds=1.0)                 # a rate that sizes every call at the whole search
    calls, call = simulated_gpu(monkeypatch, too_long=40)
    out = _pace.paced(kind, 100, 1.0, 1000, call)
    assert [i for part in out for i in part] == list(range(100))
    assert calls[0] == (0, 100) and calls[1][0] == 0
    assert all(b - a <= 20 for a, b in calls[1:])
    calls.clear()
    _pace.paced(kind, 100, 1.0, 1000, call)
    assert max(b - a for a, b in calls) <= 20                 # the next search starts within the cap


def test_a_second_timeout_and_other_errors_are_raised(monkeypatch):
    """macOS stops a process's GPU work altogether after a few timeouts: one retry, then the error."""
    monkeypatch.setattr(_pace, "TARGET", 1e9)                 # the retry is sized too large again
    calls, call = simulated_gpu(monkeypatch, too_long=40)
    _pace.record(("test", "twice"), work=1e9, seconds=1.0)
    with pytest.raises(RuntimeError, match="GPU Timeout"):
        _pace.paced(("test", "twice"), 100, 1.0, 1000, call)
    assert len(calls) == 2

    def other(a, b):
        raise RuntimeError("out of memory")

    with pytest.raises(RuntimeError, match="out of memory"):
        _pace.paced(("test", "other"), 100, 1.0, 1000, other)


def test_a_timeout_on_one_item_is_raised(monkeypatch):
    _, call = simulated_gpu(monkeypatch, too_long=0)
    with pytest.raises(RuntimeError, match="GPU Timeout"):
        _pace.paced(("test", "single"), 1, 1.0, 1000, call)


def test_a_timeout_raised_by_the_call_is_earlier_work_s_the_call_is_made_again(monkeypatch):
    monkeypatch.setattr(_pace, "settle", lambda: None)
    calls, raised = [], []

    def call(a, b):
        calls.append((a, b))
        if not raised:
            raised.append(1)
            raise RuntimeError(MACOS_TIMEOUT)
        return list(range(a, b))

    out = _pace.paced(("test", "earlier"), 10, 1.0, 1000, call)
    assert [i for part in out for i in part] == list(range(10))
    assert calls[0] == calls[1]                               # the same call again, not smaller


def test_short_calls_are_not_followed_by_a_synchronization(monkeypatch):
    """A synchronization costs about 30 us; a call too short to have timed out goes without."""
    settled = []
    monkeypatch.setattr(_pace, "settle", lambda: settled.append(1))
    _pace.paced(("test", "short"), 10, 1.0, 1000, lambda a, b: list(range(a, b)))
    assert not settled
    monkeypatch.setattr(_pace, "SETTLE_FROM", 0.0)
    _pace.paced(("test", "short"), 10, 1.0, 1000, lambda a, b: list(range(a, b)))
    assert settled
