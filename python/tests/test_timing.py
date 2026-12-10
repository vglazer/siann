"""siann._timing: the interleaved timing every choice siann makes by measuring goes through."""
from siann import _timing

import pytest


def test_rounds_alternate_the_order_within_each_group_and_keep_the_groups_order():
    seen = []

    def run(c, r):
        seen.append((r, c))
        return 1.0, 1.0, 1.0

    _timing.interleaved([["g1", "g2"], ["c1", "c2", "c3"]], run, 3)
    assert seen == [(0, "g1"), (0, "g2"), (0, "c1"), (0, "c2"), (0, "c3"),
                    (1, "g2"), (1, "g1"), (1, "c3"), (1, "c2"), (1, "c1"),
                    (2, "g1"), (2, "g2"), (2, "c1"), (2, "c2"), (2, "c3")]


def test_each_block_is_prepared_then_warmed_before_it_is_timed():
    seen = []
    _timing.interleaved([["a", "b"]], lambda c, r: seen.append(("run", c)) or (1.0, 1.0, 1.0), 2,
                        warm=lambda c: seen.append(("warm", c)), before=lambda c: seen.append(("before", c)))
    assert seen == [("before", "a"), ("warm", "a"), ("run", "a"), ("before", "b"), ("warm", "b"), ("run", "b"),
                    ("before", "b"), ("warm", "b"), ("run", "b"), ("before", "a"), ("warm", "a"), ("run", "a")]


def test_a_rate_is_the_median_over_rounds_and_the_slowest_call_the_worst_of_any():
    per_round = {"a": [(10, 1.0, 0.2), (30, 1.0, 0.5), (20, 1.0, 0.1)]}
    t = _timing.interleaved([["a"]], lambda c, r: per_round[c][r], 3)["a"]
    assert t.rate == 20 and t.rates == (10, 30, 20) and t.slowest == 0.5
    assert t.spread == pytest.approx(1.0)
    with pytest.raises(ValueError):
        _timing.interleaved([["a"]], lambda c, r: (1.0, 1.0, 1.0), 0)


def test_a_block_takes_its_least_calls_then_times_until_its_seconds_up_to_its_most():
    calls = []
    units, seconds, slowest = _timing.block(calls.append, 4, 3, 0.0, 10)
    assert calls == [0, 1, 2] and units == 12 and seconds >= 0 and slowest >= 0
    calls.clear()
    _timing.block(calls.append, 1, 1, 10.0, 5)                       # its seconds never reached: its most
    assert calls == [0, 1, 2, 3, 4]


def test_the_default_stays_unless_another_is_margin_faster():
    def timed(rates):
        return {c: _timing.Timed(r, (r,), 0.0) for c, r in rates.items()}
    assert _timing.fastest(timed({"cpu-query": 100, "cpu-query-blas": 109}), "cpu-query") == "cpu-query"
    assert _timing.fastest(timed({"cpu-query": 100, "cpu-query-blas": 111}), "cpu-query") == "cpu-query-blas"
    assert _timing.fastest(timed({"cpu-query": 100, "gpu-query": 50}), "gpu-query") == "cpu-query"
