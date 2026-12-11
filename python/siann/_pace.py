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
SETTLE_FROM = 0.1        # seconds: a call shorter than this cannot have run into macOS's limit (several seconds)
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


def cap(kind, n: int, seconds: float) -> None:
    """A call of ``kind`` over ``n`` items ran ``seconds`` and timed out: no later call of that kind takes more
    than fit in TARGET seconds at that call's own rate, and at most half as many. A cap, not a lower rate, since
    the fastest rate kept (from smaller calls) is what sized the call too large."""
    fit = int(n * TARGET / seconds) if seconds > 0 else n
    with _lock:
        _caps[kind] = min(_caps.get(kind, n), max(1, min(n // 2, fit)))


def settle() -> None:
    """Raise any error from GPU work already finished. MLX raises a command that macOS stopped for running too
    long not from the evaluation that waited for it but from the next command or synchronization (GitHub's macOS
    runner: benchmarks/results/gpu_timeout_check.txt), so each call is followed by this, to charge the error to the call
    that caused it. Its results were correct there all the same; they are computed again regardless. Only after
    calls of at least ``SETTLE_FROM`` seconds: a synchronization costs about 30 us (siann's graph on an M3 Max's
    GPU, 1 and 100 queries: benchmarks/settle_cost.py), 8% of a small search's call."""
    import sys
    mx = sys.modules.get("mlx.core")
    if mx is not None:
        mx.synchronize()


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
    (``timed_out``, found by ``settle``) is computed again in calls sized by its own rate (``cap``), once: macOS
    stops sending a process's GPU work at all after a few timeouts (its "Ignored (for causing prior/excessive
    GPU errors)"), so a second timeout raises, as does one on a single item. A timeout raised by the call itself
    belongs to earlier GPU work: the call is made again, once."""
    if width is not None:
        kind = (*kind, band(width)) if isinstance(kind, tuple) else (kind, band(width))
    out, start, retried = [], 0, False
    while start < n_items:
        stop = min(n_items, start + items(kind, per_item, most))
        t = time.perf_counter()
        try:
            result = call(start, stop)
        except RuntimeError as e:
            if retried or not timed_out(e):
                raise
            retried = True
            continue
        try:
            if time.perf_counter() - t >= SETTLE_FROM:
                settle()
        except RuntimeError as e:
            if retried or stop - start <= 1 or not timed_out(e):
                raise
            cap(kind, stop - start, time.perf_counter() - t)
            retried = True
            continue
        out.append(result)
        record(kind, (stop - start) * per_item, time.perf_counter() - t)
        start = stop
    return out
