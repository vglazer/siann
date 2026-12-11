"""GPU calls sized by time as well as by memory. An operating system ends a GPU command that runs too long (macOS
after a few seconds), and a slow GPU, such as a virtual machine's, can take that long on a call a fast one
finishes in milliseconds. Each GPU search is split into calls of at most ``TARGET`` seconds, by the fastest rate
measured in this process for that kind of work; a kind's first call is small, so that no call is sized before a
rate is known. A call that macOS still stops for running too long is retried in calls half its size, and no later
call of its kind is as large. Splitting never changes results (each query's neighbors depend on it alone)."""
import threading
import time

TARGET = 0.5             # seconds a GPU call is sized for (macOS stops a command after several)
FIRST = 16               # items in a kind's first call, before its rate is known

_rates: dict = {}        # kind -> the fastest rate measured, units of work per second
_caps: dict = {}         # kind -> the most items a call may take, after a call of that kind timed out
TIMEOUT = ("kIOGPUCommandBufferCallbackErrorTimeout", "GPU Timeout")   # in the error MLX raises when macOS stops it
_lock = threading.Lock()


def band(width: int) -> int:
    """The power of two at or above ``width``: a search's width as part of its kind, so that a call is sized only
    by rates measured at similar widths. A search's work per unit of width grows with the width (siann's graph on an
    M3 Max's GPU, SIFT's first 200,000: 18-21 ns per query per unit at 64-128, 28-51 at 512-1,024:
    benchmarks/gpu_width_cost.py), so a rate measured
    at small widths, as calibration measures first, sized calls at large ones too large: on a slower GPU (GitHub's
    macOS runners) one such call during a graph's recalibration ran past macOS's limit and failed."""
    return 1 << max(0, int(width) - 1).bit_length()


def items(kind, per_item: float, most: int) -> int:
    """How many items (queries) the next call of ``kind`` should take: at most ``most``, and as many as fit in
    TARGET seconds at the fastest rate measured, ``per_item`` units of work each; FIRST before any rate."""
    most = min(most, _caps.get(kind, most))
    rate = _rates.get(kind)
    if rate is None:
        return max(1, min(most, FIRST))
    return max(1, min(most, int(TARGET * rate / max(per_item, 1e-9))))


def timed_out(error: BaseException) -> bool:
    """Whether ``error`` is the operating system stopping a GPU command that ran too long."""
    return any(mark in str(error) for mark in TIMEOUT)


def cap(kind, n: int) -> None:
    """A call of ``kind`` over ``n`` items timed out: no later call of that kind takes more than half as many. A
    cap, not a lower rate, since the fastest rate kept (from smaller calls) is what sized the call too large."""
    with _lock:
        _caps[kind] = min(_caps.get(kind, n), max(1, n // 2))


def record(kind, work: float, seconds: float) -> None:
    """A finished call of ``kind``: ``work`` units in ``seconds``; the fastest rate is kept, since a slow
    call (a kernel compiled, the GPU busy elsewhere) can only understate it."""
    if seconds <= 0:
        return
    with _lock:
        _rates[kind] = max(_rates.get(kind, 0.0), work / seconds)


def paced(kind, n_items: int, per_item: float, most: int, call, width: int | None = None) -> list:
    """``call(start, stop)`` over [0, n_items) in calls sized by ``items``, each timed and recorded; the
    calls' results in order. ``call`` must finish its GPU work before returning (evaluate, synchronize). A search
    with a width (a graph's search width, an IVF's nprobe) gives it as ``width``: its rate is then kept apart for
    each ``band`` of widths, as a part of its kind. A call the operating system stops for running too long
    (``timed_out``) is retried from its start in smaller calls (``cap``); one over a single item raises."""
    if width is not None:
        kind = (*kind, band(width)) if isinstance(kind, tuple) else (kind, band(width))
    out, start = [], 0
    while start < n_items:
        stop = min(n_items, start + items(kind, per_item, most))
        t = time.perf_counter()
        try:
            result = call(start, stop)
        except RuntimeError as e:
            if stop - start <= 1 or not timed_out(e):
                raise
            cap(kind, stop - start)
            continue
        out.append(result)
        record(kind, (stop - start) * per_item, time.perf_counter() - t)
        start = stop
    return out
