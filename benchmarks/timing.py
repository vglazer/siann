"""Timing shared by the benchmarks. Candidates (paths, versions, settings) are compared with ``interleaved``.

Timed one after another, candidates have each been decided by drift, by caches the previous one warmed, and by
which queries each happened to get (siann's routing at one query on Music-100: the IVF chosen over a graph 7-13%
faster). ``interleaved`` runs every candidate in every round, the order reversed every other round, and gives each
round's inputs to every candidate alike; the result is each candidate's median over the rounds and its spread
(the package's own choices by timing follow the same rules in siann._timing, which the benchmarks cannot use:
they also time releases without it):

    from timing import interleaved
    stats = interleaved({p: (lambda r, p=p: search_rate(p, queries_for(r))) for p in paths}, rounds=7)
    print(stats["cpu-graph"])       # 17,690 (16,980-18,120 over 7 rounds)

``throughput`` times one search alone (the IVF comparisons, ivf_cpu.py and ivf_torch.py)."""
from __future__ import annotations

import statistics
import time
from collections.abc import Callable, Hashable
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Stats:
    """One candidate's measurements over the rounds: the median, the extremes, and every value in round order."""
    median: float
    low: float
    high: float
    values: tuple[float, ...]

    @property
    def spread(self) -> float:
        """The range over the rounds as a share of the median (0.06: within 6%)."""
        return (self.high - self.low) / self.median if self.median else 0.0

    def __str__(self) -> str:
        return f"{self.median:,.0f} ({self.low:,.0f}-{self.high:,.0f} over {len(self.values)} rounds)"


def interleaved(cases: dict[Hashable, Callable[[int], float]], rounds: int = 5,
                warm: bool = True) -> dict[Hashable, Stats]:
    """Each case is called with the round's number (0, 1, ...) and returns its measurement for that round (a
    rate, or a time: only medians are taken); a case chooses its inputs by the round, alike for every case, so
    that each round's candidates see the same inputs and the rounds see different ones. Every case runs once in
    each round, in the given order in even rounds and reversed in odd ones; with ``warm``, each is first called
    once, its result unused, with round -1."""
    if rounds < 1:
        raise ValueError("rounds must be at least 1")
    order = list(cases)
    if warm:
        for c in order:
            cases[c](-1)
    values: dict[Hashable, list[float]] = {c: [] for c in order}
    for r in range(rounds):
        for c in (order if r % 2 == 0 else order[::-1]):
            values[c].append(float(cases[c](r)))
    return {c: Stats(statistics.median(v), min(v), max(v), tuple(v)) for c, v in values.items()}


def throughput(search, xq: np.ndarray, batch: int, repeats: int = 3) -> tuple[float, np.ndarray]:
    """Queries per second (median of `repeats`, after a warm-up) and the results, searching `batch`
    queries per call."""
    def run():
        return np.concatenate([search(xq[s:s + batch]) for s in range(0, len(xq), batch)])
    found = run()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        found = run()
        times.append(time.perf_counter() - start)
    return len(xq) / sorted(times)[len(times) // 2], found
