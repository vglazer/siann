"""Choosing by timing, interleaved: the scan a graph build finds each vector's nearest with, and siann.tune's
choice between the CPU and the GPU for exact search, time their candidates here (routing times its own, in
_ivf.measure_routes: at one query interleaved the same way).

Timed one after another, candidates have each been decided by drift, by caches the previous one warmed, and by
which queries each happened to get (routing at one query on Music-100, 4 Linux CPUs: an IVF path chosen in 3
builds of 4 over a graph 7-13% faster). So every candidate runs in every round, the order reversed every other
round; each round gives its inputs to every candidate alike, and other inputs than the round before; a candidate's
rate is its median over the rounds. Within a round each candidate's calls run back to back in a block, as in a
stream of searches, after an untimed warm-up call. The decision between the rates (a default kept unless another
is MARGIN faster) is siann::routes', in Rust. benchmarks/timing.py's ``interleaved`` follows the same rules for the
benchmarks, which also time releases without this module."""
from __future__ import annotations

import statistics
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class Timed:
    """One candidate's timing: its rate (units per second; the median over the rounds of each round's rate),
    each round's rate, and its slowest call in seconds."""
    rate: float
    rates: tuple[float, ...]
    slowest: float

    @property
    def spread(self) -> float:
        """The range of the rounds' rates as a share of the median (0.06: within 6%)."""
        return (max(self.rates) - min(self.rates)) / self.rate if self.rate else 0.0


def pause(seconds: float) -> None:
    """Busy for ``seconds``, as a caller's own work between searches is."""
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        pass


def block(call: Callable[[int], object], units: float, min_calls: int, min_seconds: float, max_calls: int,
          gap: float = 0.0) -> tuple[float, float, float]:
    """Calls ``call(0)``, ``call(1)``, ... back to back (each on other inputs, of ``units`` units of work), until
    there are at least ``min_calls`` taking ``min_seconds`` in all, at most ``max_calls``; after each, ``gap``
    seconds' pause, untimed. Returns the units done, their seconds and the slowest call's."""
    times: list[float] = []
    while len(times) < min_calls or (sum(times) < min_seconds and len(times) < max_calls):
        start = time.perf_counter()
        call(len(times))
        times.append(time.perf_counter() - start)
        if gap:
            pause(gap)
    return units * len(times), sum(times), max(times)


def interleaved(groups: Sequence[Sequence[str]], run: Callable[[str, int], tuple[float, float, float]],
                rounds: int, warm: Callable[[str], object] | None = None,
                before: Callable[[str], object] | None = None) -> dict[str, Timed]:
    """Times every candidate of ``groups`` in each of ``rounds`` rounds. ``run(name, r)`` times candidate
    ``name``'s block in round ``r`` (inputs chosen by ``r``, alike for every candidate; ``block`` does the timing)
    and returns (units, seconds, slowest call). A round runs the groups in the order given, and within each group
    its candidates in the given order in even rounds, reversed in odd ones: a group that must not follow another
    (a GPU's paths, slower after the CPU's) is given first. ``before(name)`` is called before each block (a GPU
    path's cache cleared), then ``warm(name)``, untimed."""
    if rounds < 1:
        raise ValueError("rounds must be at least 1")
    rates: dict[str, list[float]] = {c: [] for g in groups for c in g}
    slowest: dict[str, float] = dict.fromkeys(rates, 0.0)
    for r in range(rounds):
        for g in groups:
            for c in (g if r % 2 == 0 else list(g)[::-1]):
                if before is not None:
                    before(c)
                if warm is not None:
                    warm(c)
                units, seconds, worst = run(c, r)
                rates[c].append(units / seconds if seconds > 0 else float("inf"))
                slowest[c] = max(slowest[c], worst)
    return {c: Timed(statistics.median(v), tuple(v), slowest[c]) for c, v in rates.items()}


def fastest(timed: dict[str, Timed], default: str) -> str:
    """The candidate to take: ``default`` unless another is MARGIN faster (siann::routes::ranked), then the
    fastest."""
    from ._cpu import ranked_with_margin
    return ranked_with_margin([(c, t.rate) for c, t in timed.items()], default)[0]
