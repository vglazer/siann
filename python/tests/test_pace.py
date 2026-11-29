"""siann._pace: GPU calls sized by time. A kind's first call is small; later calls take as many items as fit in
TARGET seconds at the fastest rate seen; the results are the calls' in order, whatever the split."""
import time

from siann import _pace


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
